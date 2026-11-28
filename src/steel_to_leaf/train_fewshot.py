"""Run one deterministic PlantVillage few-shot experiment."""

import argparse
import csv
import io
import json
import random
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from .model import create_resnet18
from .train import ManifestDataset, evaluate, get_device, seed_everything, train_one_epoch


def select_few_shot_rows(
    train_rows: list[dict[str, str]],
    classes: list[str],
    shot_sizes: list[int],
    seed: int,
) -> dict[int, list[dict[str, str]]]:
    if not shot_sizes or any(size <= 0 for size in shot_sizes):
        raise ValueError("Few-shot sample sizes must be positive integers.")
    if len(set(shot_sizes)) != len(shot_sizes):
        raise ValueError("Few-shot sample sizes must be unique.")

    grouped = {class_name: [] for class_name in classes}
    for row in train_rows:
        if row["class"] not in grouped:
            raise ValueError(f"Unknown class in few-shot training rows: {row['class']}")
        grouped[row["class"]].append(row)

    max_shots = max(shot_sizes)
    sampled_by_class = {}
    for class_index, class_name in enumerate(classes):
        candidates = sorted(grouped[class_name], key=lambda row: row["path"])
        if len(candidates) < max_shots:
            raise ValueError(
                f"Class {class_name!r} has {len(candidates)} training images; "
                f"{max_shots} are required."
            )
        class_rng = random.Random(seed + class_index)
        class_rng.shuffle(candidates)
        sampled_by_class[class_name] = candidates[:max_shots]

    selections = {}
    for size in sorted(shot_sizes):
        selections[size] = [
            sampled_by_class[class_name][index]
            for class_name in classes
            for index in range(size)
        ]
    return selections


def write_sample_manifest(
    path: Path,
    selections: dict[int, list[dict[str, str]]],
) -> None:
    rows = []
    for size, sample_rows in sorted(selections.items()):
        class_order = {}
        for row in sample_rows:
            sample_index = class_order.get(row["class"], 0) + 1
            class_order[row["class"]] = sample_index
            rows.append({
                "samples_per_class": size,
                "class": row["class"],
                "sample_index_within_class": sample_index,
                "path": row["path"],
                "sha256": row.get("sha256", ""),
            })
    fields = [
        "samples_per_class", "class", "sample_index_within_class", "path", "sha256",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    expected_text = buffer.getvalue()
    if path.exists():
        if path.read_bytes() != expected_text.encode("utf-8"):
            raise FileExistsError(
                f"Sample manifest exists with different contents; refusing to replace: {path}"
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(expected_text, encoding="utf-8")


def transform_pair(image_size: int):
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    return train_transform, eval_transform


def initialize_model(
    experiment: str,
    num_classes: int,
    source_checkpoints: dict[str, str],
    device: torch.device,
):
    model = create_resnet18(
        num_classes,
        pretrained=experiment == "B",
    )
    if experiment in {"C1", "C2"}:
        checkpoint_path = Path(source_checkpoints[experiment])
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Steel-pretrained checkpoint for {experiment} is missing: "
                f"{checkpoint_path}"
            )
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        source_state = checkpoint["model_state_dict"]
        transferable_state = {
            key: value for key, value in source_state.items()
            if not key.startswith("fc.")
        }
        incompatible = model.load_state_dict(transferable_state, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"Unexpected transfer weights: {incompatible.unexpected_keys}"
            )
        if set(incompatible.missing_keys) != {"fc.weight", "fc.bias"}:
            raise RuntimeError(
                f"Unexpected missing transfer weights: {incompatible.missing_keys}"
            )
    return model.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/few_shot.yaml"))
    parser.add_argument("--experiment", choices=["A", "B", "C1", "C2"], required=True)
    parser.add_argument("--shots", type=int, choices=[10, 25, 50, 100], required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Create/verify the deterministic sample manifest without training.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow replacing this run's checkpoint and result files.",
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    shot_sizes = [int(value) for value in config["samples_per_class"]]
    if args.shots not in shot_sizes:
        parser.error(f"{args.shots} is not configured in {args.config}")
    seed_everything(seed)

    manifest_path = Path(config["plantvillage"]["manifest"])
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        all_rows = list(csv.DictReader(handle))
    classes = sorted({row["class"] for row in all_rows})
    train_rows = [
        row for row in all_rows if row["split"] == config["plantvillage"]["train_split"]
    ]
    selections = select_few_shot_rows(train_rows, classes, shot_sizes, seed)
    sample_manifest_path = Path(config["output"]["sample_manifest"])
    write_sample_manifest(sample_manifest_path, selections)

    selected_rows = selections[args.shots]
    expected_count = args.shots * len(classes)
    if len(selected_rows) != expected_count:
        raise RuntimeError(
            f"Selected {len(selected_rows)} records, expected {expected_count}."
        )
    print(
        f"Few-shot sample ready: {args.shots} per class × {len(classes)} classes "
        f"= {len(selected_rows)} training images",
        flush=True,
    )
    print(f"Sample manifest: {sample_manifest_path}", flush=True)
    if args.dry_run:
        return

    checkpoint_dir = Path(config["output"]["checkpoints"])
    results_dir = Path(config["output"]["results"])
    checkpoint_path = checkpoint_dir / (
        f"fewshot_{args.experiment}_{args.shots}perclass_seed_{seed}.pt"
    )
    result_path = results_dir / (
        f"fewshot_{args.experiment}_{args.shots}perclass_seed_{seed}.json"
    )
    existing = [path for path in (checkpoint_path, result_path) if path.exists()]
    if existing and not args.force:
        raise FileExistsError(
            "Refusing to overwrite existing few-shot run outputs; use --force "
            f"only if replacement is intended: {existing}"
        )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_transform, eval_transform = transform_pair(int(config["image_size"]))
    validation_rows = [
        row for row in all_rows
        if row["split"] == config["plantvillage"]["validation_split"]
    ]
    test_rows = [
        row for row in all_rows
        if row["split"] == config["plantvillage"]["test_split"]
    ]
    class_to_idx = {name: index for index, name in enumerate(classes)}
    batch_size = int(config["batch_size"])
    workers = int(config["workers"])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        ManifestDataset(selected_rows, class_to_idx, train_transform),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        generator=generator,
    )
    validation_loader = DataLoader(
        ManifestDataset(validation_rows, class_to_idx, eval_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
    )
    test_loader = DataLoader(
        ManifestDataset(test_rows, class_to_idx, eval_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
    )

    device = get_device()
    model = initialize_model(
        args.experiment,
        len(classes),
        config["source_checkpoints"],
        device,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )

    history = []
    best_macro_f1 = -1.0
    patience = 0
    epoch_progress = tqdm(
        range(int(config["epochs"])),
        desc=f"fewshot {args.experiment} {args.shots}/class",
        unit="epoch",
    )
    for epoch in epoch_progress:
        loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        validation = evaluate(model, validation_loader, device, classes)
        history.append({
            "epoch": epoch + 1,
            "train_loss": loss,
            "validation": validation,
        })
        epoch_progress.set_postfix(
            loss=f"{loss:.4f}",
            macro_f1=f"{validation['macro_f1']:.4f}",
        )
        print(
            f"fewshot={args.experiment} shots={args.shots} seed={seed} "
            f"epoch={epoch + 1} loss={loss:.6f} "
            f"val_macro_f1={validation['macro_f1']:.6f}",
            flush=True,
        )
        if validation["macro_f1"] > best_macro_f1 + float(config["minimum_delta"]):
            best_macro_f1 = validation["macro_f1"]
            patience = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "seed": seed,
                "experiment": args.experiment,
                "samples_per_class": args.shots,
                "selected_training_paths": [row["path"] for row in selected_rows],
            }, checkpoint_path)
        else:
            patience += 1
            if patience >= int(config["patience"]):
                print("Early stopping triggered", flush=True)
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, device, classes)
    result = {
        "experiment": args.experiment,
        "initialization": {
            "A": "random",
            "B": "ImageNet",
            "C1": "random_then_NEU_CLS",
            "C2": "ImageNet_then_NEU_CLS",
        }[args.experiment],
        "seed": seed,
        "samples_per_class": args.shots,
        "class_count": len(classes),
        "selected_training_count": len(selected_rows),
        "sample_manifest": str(sample_manifest_path),
        "fixed_validation_count": len(validation_rows),
        "fixed_test_count": len(test_rows),
        "device": str(device),
        "epochs_completed": len(history),
        "best_validation_macro_f1": best_macro_f1,
        "checkpoint": str(checkpoint_path),
        "history": history,
        "test": test_metrics,
        "interpretation": (
            "Exploratory single-seed result on the original PlantVillage split; "
            "inherits the documented fallback leaf-group overlap caveat."
        ),
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(test_metrics, indent=2), flush=True)
    print(f"result {result_path}", flush=True)


if __name__ == "__main__":
    main()
