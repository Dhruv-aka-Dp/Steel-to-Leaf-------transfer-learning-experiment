import argparse
import csv
import json
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from .model import create_resnet18
from .train import ManifestDataset, evaluate, seed_everything, train_one_epoch, get_device


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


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


def limit_rows(rows: list[dict[str, str]], limit: int) -> list[dict[str, str]]:
    return rows[:limit] if limit else rows


def train_stage(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    classes: list[str],
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience_limit: int,
    minimum_delta: float,
    checkpoint_path: Path,
    stage_label: str,
    seed: int,
) -> tuple[dict, list[dict]]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    history = []
    best_macro_f1 = -1.0
    patience = 0
    epoch_progress = tqdm(range(epochs), desc=stage_label, unit="epoch")
    for epoch in epoch_progress:
        loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        validation = evaluate(model, validation_loader, device, classes)
        history.append({"epoch": epoch + 1, "train_loss": loss, "validation": validation})
        epoch_progress.set_postfix(loss=f"{loss:.4f}", macro_f1=f"{validation['macro_f1']:.4f}")
        print(
            f"{stage_label} epoch={epoch + 1} loss={loss:.6f} "
            f"val_macro_f1={validation['macro_f1']:.6f}",
            flush=True,
        )
        if validation["macro_f1"] > best_macro_f1 + minimum_delta:
            best_macro_f1 = validation["macro_f1"]
            patience = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "seed": seed,
                "stage": stage_label,
            }, checkpoint_path)
        else:
            patience += 1
            if patience >= patience_limit:
                print(f"{stage_label}: early stopping triggered", flush=True)
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    return {"best_validation_macro_f1": best_macro_f1, "checkpoint": str(checkpoint_path)}, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Run steel-to-PlantVillage transfer experiments C1/C2")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/steel_transfer.yaml"))
    parser.add_argument("--experiment", choices=["C1", "C2"], required=True)
    parser.add_argument("--limit", type=int, default=0, help="Limit each split for smoke tests only")
    parser.add_argument("--source-epochs", type=int)
    parser.add_argument("--target-epochs", type=int)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    experiment_config = config["experiments"][args.experiment]
    seed = int(config["seed"])
    seed_everything(seed)

    checkpoints = Path(config["output"]["checkpoints"])
    results_dir = Path(config["output"]["results"])
    checkpoints.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_transform, eval_transform = transform_pair(int(config["image_size"]))
    device = get_device()

    steel_rows = read_manifest(Path(config["steel"]["manifest"]))
    steel_classes = sorted({row["class"] for row in steel_rows})
    steel_class_to_idx = {name: index for index, name in enumerate(steel_classes)}
    steel_splits = {
        split: limit_rows([row for row in steel_rows if row["split"] == split], args.limit)
        for split in ("train", "validation", "test")
    }
    steel_train_loader = DataLoader(
        ManifestDataset(steel_splits["train"], steel_class_to_idx, train_transform),
        batch_size=int(config["batch_size"]), shuffle=True, num_workers=int(config["workers"]),
    )
    steel_validation_loader = DataLoader(
        ManifestDataset(steel_splits["validation"], steel_class_to_idx, eval_transform),
        batch_size=int(config["batch_size"]), shuffle=False, num_workers=int(config["workers"]),
    )
    steel_test_loader = DataLoader(
        ManifestDataset(steel_splits["test"], steel_class_to_idx, eval_transform),
        batch_size=int(config["batch_size"]), shuffle=False, num_workers=int(config["workers"]),
    )

    source_model = create_resnet18(
        len(steel_classes), pretrained=bool(experiment_config["pretrained"])
    ).to(device)
    source_checkpoint_path = checkpoints / f"experiment_{args.experiment}_steel_seed_{seed}.pt"
    source_info, source_history = train_stage(
        source_model,
        steel_train_loader,
        steel_validation_loader,
        steel_classes,
        device,
        args.source_epochs or int(config["source_epochs"]),
        float(config["learning_rate"]),
        float(config["weight_decay"]),
        int(config["patience"]),
        float(config["minimum_delta"]),
        source_checkpoint_path,
        f"{args.experiment} steel",
        seed,
    )
    source_test_metrics = evaluate(source_model, steel_test_loader, device, steel_classes)

    plant_rows = read_manifest(Path(config["plantvillage"]["manifest"]))
    plant_classes = sorted({row["class"] for row in plant_rows})
    plant_class_to_idx = {name: index for index, name in enumerate(plant_classes)}
    plant_splits = {
        split: limit_rows([row for row in plant_rows if row["split"] == split], args.limit)
        for split in ("train", "validation", "test")
    }
    plant_train_loader = DataLoader(
        ManifestDataset(plant_splits["train"], plant_class_to_idx, train_transform),
        batch_size=int(config["batch_size"]), shuffle=True, num_workers=int(config["workers"]),
    )
    plant_validation_loader = DataLoader(
        ManifestDataset(plant_splits["validation"], plant_class_to_idx, eval_transform),
        batch_size=int(config["batch_size"]), shuffle=False, num_workers=int(config["workers"]),
    )
    plant_test_loader = DataLoader(
        ManifestDataset(plant_splits["test"], plant_class_to_idx, eval_transform),
        batch_size=int(config["batch_size"]), shuffle=False, num_workers=int(config["workers"]),
    )

    target_model = create_resnet18(len(plant_classes), pretrained=False)
    source_state = source_model.state_dict()
    target_state = target_model.state_dict()
    transferable_state = {
        key: value for key, value in source_state.items()
        if key in target_state and not key.startswith("fc.")
    }
    incompatible = target_model.load_state_dict(transferable_state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected transfer weights: {incompatible.unexpected_keys}")
    if set(incompatible.missing_keys) != {"fc.weight", "fc.bias"}:
        raise RuntimeError(f"Unexpected missing transfer weights: {incompatible.missing_keys}")
    target_model = target_model.to(device)

    target_checkpoint_path = checkpoints / f"experiment_{args.experiment}_seed_{seed}.pt"
    target_info, target_history = train_stage(
        target_model,
        plant_train_loader,
        plant_validation_loader,
        plant_classes,
        device,
        args.target_epochs or int(config["target_epochs"]),
        float(config["learning_rate"]),
        float(config["weight_decay"]),
        int(config["patience"]),
        float(config["minimum_delta"]),
        target_checkpoint_path,
        f"{args.experiment} plant",
        seed,
    )
    target_checkpoint = torch.load(target_checkpoint_path, map_location=device, weights_only=True)
    target_model.load_state_dict(target_checkpoint["model_state_dict"])
    target_test_metrics = evaluate(target_model, plant_test_loader, device, plant_classes)

    result = {
        "experiment": args.experiment,
        "initialization": experiment_config["initialization"],
        "seed": seed,
        "device": str(device),
        "source": {
            "dataset": "NEU-CLS",
            "classes": steel_classes,
            "train_count": len(steel_splits["train"]),
            "validation_count": len(steel_splits["validation"]),
            "test_count": len(steel_splits["test"]),
            **source_info,
            "history": source_history,
            "test": source_test_metrics,
        },
        "target": {
            "dataset": "PlantVillage",
            "classes": plant_classes,
            "train_count": len(plant_splits["train"]),
            "validation_count": len(plant_splits["validation"]),
            "test_count": len(plant_splits["test"]),
            **target_info,
            "history": target_history,
            "test": target_test_metrics,
        },
    }
    result_path = results_dir / f"experiment_{args.experiment}_seed_{seed}.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"result {result_path}", flush=True)


if __name__ == "__main__":
    main()
