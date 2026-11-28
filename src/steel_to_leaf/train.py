import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from .model import create_resnet18


class ManifestDataset(Dataset):
    def __init__(self, rows, class_to_idx, transform):
        self.rows = rows
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["path"]) as image:
            image = image.convert("RGB")
        return self.transform(image), self.class_to_idx[row["class"]]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    progress = tqdm(loader, desc="train", leave=False)
    for images, labels in progress:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device, classes):
    model.eval()
    y_true, y_pred = [], []
    progress = tqdm(loader, desc="evaluate", leave=False)
    for images, labels in progress:
        logits = model(images.to(device))
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        y_true.extend(labels.tolist())
    report = classification_report(y_true, y_pred, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0)
    return {
        "accuracy": sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "per_class": {name: report[name] for name in classes},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/ab_baseline.yaml"))
    parser.add_argument("--experiment", choices=["A", "B"], required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    seed = int(config["seed"])
    epochs = args.epochs or int(config["epochs"])
    batch_size = args.batch_size or int(config["batch_size"])
    pretrained = bool(config["experiments"][args.experiment]["pretrained"])
    seed_everything(seed)

    manifest = Path(config["plantvillage"]["manifest"])
    all_rows = list(csv.DictReader(manifest.open()))
    classes = sorted({row["class"] for row in all_rows})
    class_to_idx = {name: index for index, name in enumerate(classes)}

    split_rows = {}
    for split in ("train", "validation", "test"):
        rows = [row for row in all_rows if row["split"] == split]
        if args.limit:
            rows = rows[:args.limit]
        split_rows[split] = rows

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(config["image_size"], scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(config["image_size"] + 32),
        transforms.CenterCrop(config["image_size"]),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    train_loader = DataLoader(ManifestDataset(split_rows["train"], class_to_idx, train_transform), batch_size=batch_size, shuffle=True, num_workers=config["workers"])
    validation_loader = DataLoader(ManifestDataset(split_rows["validation"], class_to_idx, eval_transform), batch_size=batch_size, shuffle=False, num_workers=config["workers"])

    device = get_device()
    model = create_resnet18(len(classes), pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))

    checkpoint_dir = Path(config["output"]["checkpoints"])
    results_dir = Path(config["output"]["results"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"experiment_{args.experiment}_seed_{seed}.pt"

    history = []
    best_macro_f1 = -1.0
    patience = 0
    epoch_progress = tqdm(range(epochs), desc=f"experiment {args.experiment}", unit="epoch")
    for epoch in epoch_progress:
        loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        validation_metrics = evaluate(model, validation_loader, device, classes)
        history.append({"epoch": epoch + 1, "train_loss": loss, "validation": validation_metrics})
        epoch_progress.set_postfix(loss=f"{loss:.4f}", macro_f1=f"{validation_metrics['macro_f1']:.4f}")
        print(f"experiment={args.experiment} epoch={epoch + 1} loss={loss:.6f} val_macro_f1={validation_metrics['macro_f1']:.6f}")
        if validation_metrics["macro_f1"] > best_macro_f1 + float(config["minimum_delta"]):
            best_macro_f1 = validation_metrics["macro_f1"]
            patience = 0
            torch.save({"model_state_dict": model.state_dict(), "classes": classes, "seed": seed, "experiment": args.experiment}, checkpoint_path)
        else:
            patience += 1
            if patience >= int(config["patience"]):
                print("Early stopping triggered")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loader = DataLoader(ManifestDataset(split_rows["test"], class_to_idx, eval_transform), batch_size=batch_size, shuffle=False, num_workers=config["workers"])
    test_metrics = evaluate(model, test_loader, device, classes)

    output = {
        "experiment": args.experiment,
        "initialization": config["experiments"][args.experiment]["initialization"],
        "seed": seed,
        "device": str(device),
        "epochs_completed": len(history),
        "checkpoint": str(checkpoint_path),
        "history": history,
        "test": test_metrics,
    }
    result_path = results_dir / f"experiment_{args.experiment}_seed_{seed}.json"
    result_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(test_metrics, indent=2))
    print("result", result_path)


if __name__ == "__main__":
    main()
