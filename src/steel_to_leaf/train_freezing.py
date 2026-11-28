"""Compare frozen-feature and last-stage fine-tuning on PlantVillage."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from .model import create_resnet18
from .train import ManifestDataset, evaluate, get_device, seed_everything

EXPERIMENTS = ("A", "B", "C1", "C2")
VARIANTS = ("linear_probe", "layer4")
TEMPERATURE_STATUS = "N/A(root req.)"


def configure_trainable_layers(model: nn.Module, variant: str) -> list[str]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown freezing variant: {variant}")
    model.requires_grad_(False)
    model.fc.requires_grad_(True)
    if variant == "layer4":
        model.layer4.requires_grad_(True)
        return ["layer4", "fc"]
    return ["fc"]


def set_training_modes(model: nn.Module, variant: str) -> None:
    model.train()
    if variant == "linear_probe":
        for module in (
            model.conv1, model.bn1, model.layer1, model.layer2,
            model.layer3, model.layer4,
        ):
            module.eval()
        model.fc.train()
        return
    for module in (
        model.conv1, model.bn1, model.layer1, model.layer2, model.layer3,
    ):
        module.eval()
    model.layer4.train()
    model.fc.train()


def initialize_model(experiment: str, classes: list[str], seed: int) -> nn.Module:
    seed_everything(seed)
    pretrained = experiment in {"B", "C2"}
    model = create_resnet18(len(classes), pretrained=pretrained)
    if experiment in {"C1", "C2"}:
        source_path = Path(f"experiments/checkpoints/experiment_{experiment}_steel_seed_{seed}.pt")
        if not source_path.is_file():
            raise FileNotFoundError(f"Steel checkpoint missing for {experiment}: {source_path}")
        source = torch.load(source_path, map_location="cpu", weights_only=True)
        transferable = {
            key: value for key, value in source["model_state_dict"].items()
            if not key.startswith("fc.")
        }
        incompatible = model.load_state_dict(transferable, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(f"Unexpected transfer keys: {incompatible.unexpected_keys}")
        if set(incompatible.missing_keys) != {"fc.weight", "fc.bias"}:
            raise RuntimeError(f"Unexpected missing transfer keys: {incompatible.missing_keys}")
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    return model


def make_transforms(image_size: int):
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


def train_epoch(model, loader, optimizer, device, variant):
    set_training_modes(model, variant)
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    progress = tqdm(
        loader, desc="train", leave=False,
        postfix={"temp": TEMPERATURE_STATUS},
    )
    for images, labels in progress:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run(args) -> None:
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    seed_everything(seed)
    device = get_device()
    manifest = Path(config["plantvillage"]["manifest"])
    rows = read_manifest(manifest)
    classes = sorted({row["class"] for row in rows})
    class_to_idx = {name: index for index, name in enumerate(classes)}

    splits = {
        split: [row for row in rows if row["split"] == config["plantvillage"][f"{split}_split"]]
        for split in ("train", "validation", "test")
    }
    if args.limit:
        splits = {split: values[:args.limit] for split, values in splits.items()}
    if not all(splits.values()):
        raise ValueError("Manifest split is empty; check config and split values.")

    train_transform, eval_transform = make_transforms(int(config["image_size"]))
    batch_size = int(config["batch_size"])
    workers = int(config["workers"])
    train_loader = DataLoader(
        ManifestDataset(splits["train"], class_to_idx, train_transform),
        batch_size=batch_size, shuffle=True, num_workers=workers,
    )
    validation_loader = DataLoader(
        ManifestDataset(splits["validation"], class_to_idx, eval_transform),
        batch_size=batch_size, shuffle=False, num_workers=workers,
    )
    test_loader = DataLoader(
        ManifestDataset(splits["test"], class_to_idx, eval_transform),
        batch_size=batch_size, shuffle=False, num_workers=workers,
    )

    checkpoints = Path(config["output"]["checkpoints"])
    results_dir = Path(config["output"]["results"])
    checkpoints.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_limit{args.limit}" if args.limit else ""
    checkpoint_path = checkpoints / (
        f"freeze_{args.experiment}_{args.variant}_seed_{seed}{suffix}.pt"
    )
    result_path = results_dir / (
        f"freeze_{args.experiment}_{args.variant}_seed_{seed}{suffix}.json"
    )
    existing = [path for path in (checkpoint_path, result_path) if path.exists()]
    if existing and not args.force:
        raise FileExistsError(
            f"Refusing to overwrite freezing outputs: {existing}; pass --force to replace."
        )

    model = initialize_model(args.experiment, classes, seed)
    trainable_layers = configure_trainable_layers(model, args.variant)
    model._freezing_variant = args.variant
    model.to(device)
    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    max_epochs = args.epochs or int(config["epochs"])
    patience_limit = int(config["patience"])
    minimum_delta = float(config["minimum_delta"])
    best_macro_f1 = -1.0
    patience = 0
    history = []
    started = time.monotonic()
    epoch_progress = tqdm(
        range(max_epochs),
        desc=f"{args.experiment}/{args.variant}",
        unit="epoch",
        postfix={"device": str(device), "temperature": TEMPERATURE_STATUS},
    )
    for epoch in epoch_progress:
        loss = train_epoch(model, train_loader, optimizer, device, args.variant)
        validation = evaluate(model, validation_loader, device, classes)
        history.append({
            "epoch": epoch + 1,
            "train_loss": loss,
            "validation_macro_f1": validation["macro_f1"],
            "validation_accuracy": validation["accuracy"],
        })
        epoch_progress.set_postfix(
            loss=f"{loss:.4f}",
            val_macro_f1=f"{validation['macro_f1']:.4f}",
            device=str(device),
            temp=TEMPERATURE_STATUS,
        )
        print(
            f"experiment={args.experiment} variant={args.variant} "
            f"epoch={epoch + 1} val_macro_f1={validation['macro_f1']:.6f}",
            flush=True,
        )
        if validation["macro_f1"] > best_macro_f1 + minimum_delta:
            best_macro_f1 = validation["macro_f1"]
            patience = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "seed": seed,
                "experiment": args.experiment,
                "variant": args.variant,
                "trainable_layers": trainable_layers,
            }, checkpoint_path)
        else:
            patience += 1
            if patience >= patience_limit:
                print("Early stopping triggered", flush=True)
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, device, classes)
    output = {
        "experiment": args.experiment,
        "variant": args.variant,
        "initialization": {
            "A": "random",
            "B": "ImageNet",
            "C1": "NEU-CLS from random",
            "C2": "NEU-CLS from ImageNet",
        }[args.experiment],
        "seed": seed,
        "device": str(device),
        "temperature_telemetry": TEMPERATURE_STATUS,
        "trainable_layers": trainable_layers,
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "manifest": str(manifest),
        "split_counts": {key: len(value) for key, value in splits.items()},
        "classes": classes,
        "epochs_completed": len(history),
        "best_validation_macro_f1": best_macro_f1,
        "elapsed_seconds": time.monotonic() - started,
        "checkpoint": str(checkpoint_path),
        "history": history,
        "test": test_metrics,
    }
    result_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(
        f"COMPLETE {args.experiment}/{args.variant} "
        f"test_macro_f1={test_metrics['macro_f1']:.6f} "
        f"result={result_path}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/ab_baseline.yaml"))
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--limit", type=int, default=0, help="Limit split rows for smoke tests.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or a positive integer.")
    run(args)


if __name__ == "__main__":
    main()
