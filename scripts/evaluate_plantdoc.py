#!/usr/bin/env python3
"""Evaluate full-data PlantVillage checkpoints on audited PlantDoc candidates."""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from src.steel_to_leaf.model import create_resnet18
if __package__:
    from scripts._paths import portable_path
else:
    from _paths import portable_path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ("A", "B", "C1", "C2")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
TEMPERATURE_STATUS = "N/A(root req.)"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_candidate_manifest(path):
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            image_path = Path(row["path"])
            if not image_path.is_absolute():
                image_path = ROOT / image_path
            if row["split"] != "test":
                raise ValueError(f"Non-test record in external candidate manifest: {row}")
            if not row.get("plantvillage_class") or not row.get("sha256"):
                raise ValueError(f"Candidate manifest row lacks mapped label or SHA-256: {row}")
            if not image_path.is_file():
                raise FileNotFoundError(f"PlantDoc candidate image is missing: {image_path}")
            actual_digest = sha256_file(image_path)
            if actual_digest != row["sha256"]:
                raise ValueError(f"SHA-256 mismatch for PlantDoc candidate: {image_path}")
            rows.append({**row, "resolved_path": image_path})
    if not rows:
        raise ValueError(f"No candidate images found in {path}")
    return rows


def load_model(experiment, class_count, expected_classes, device, checkpoint_dir):
    checkpoint_path = checkpoint_dir / f"experiment_{experiment}_seed_42.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing pathway checkpoint: {checkpoint_path}")
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    if checkpoint.get("seed") != 42:
        raise ValueError(f"Unexpected seed in {checkpoint_path}: {checkpoint.get('seed')}")
    checkpoint_classes = checkpoint.get("classes")
    if checkpoint_classes != expected_classes:
        raise ValueError(
            f"Checkpoint class order differs for {experiment}: {checkpoint_path}"
        )
    model = create_resnet18(class_count, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint_path


class PlantDocDataset(Dataset):
    def __init__(self, rows, class_to_index, transform):
        self.rows = rows
        self.class_to_index = class_to_index
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["resolved_path"]) as image:
            image = image.convert("RGB")
        image = self.transform(image)
        return image, self.class_to_index[row["plantvillage_class"]], row["path"]


def summarize_predictions(target_names, y_true, y_pred):
    if not target_names:
        raise ValueError("At least one mapped target class is required.")
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("Prediction arrays must be non-empty and have equal length.")
    other_index = len(target_names)
    label_names = [*target_names, "outside_mapped_labels"]
    collapsed_predictions = [
        prediction if 0 <= prediction < other_index else other_index
        for prediction in y_pred
    ]
    labels = list(range(len(label_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        collapsed_predictions,
        labels=labels,
        zero_division=0,
    )
    matrix = np.zeros((len(label_names), len(label_names)), dtype=np.int64)
    for actual, predicted in zip(y_true, collapsed_predictions):
        matrix[actual][predicted] += 1
    total = len(y_true)
    correct = int(np.trace(matrix))
    target_recall = recall[:len(target_names)]
    return {
        "sample_count": total,
        "accuracy": correct / total,
        "balanced_accuracy": float(np.mean(target_recall)),
        "macro_precision": float(np.mean(precision[:len(target_names)])),
        "macro_recall": float(np.mean(target_recall)),
        "macro_f1": float(np.mean(f1[:len(target_names)])),
        "predictions_outside_mapped_label_count": int(
            sum(prediction == other_index for prediction in collapsed_predictions)
        ),
        "predictions_outside_mapped_label_fraction": float(
            sum(prediction == other_index for prediction in collapsed_predictions) / total
        ),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(label_names)
        },
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": label_names,
    }


@torch.inference_mode()
def infer(model, loader, device, checkpoint_classes):
    predictions = []
    for images, labels, paths in tqdm(
        loader,
        desc="PlantDoc inference",
        unit="batch",
        postfix={"device": str(device), "temp": TEMPERATURE_STATUS},
    ):
        logits = model(images.to(device))
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted = probabilities.max(dim=1)
        for index, path in enumerate(paths):
            class_index = int(predicted[index].item())
            predictions.append({
                "path": path,
                "true_index": int(labels[index].item()),
                "predicted_index": class_index,
                "predicted_class": checkpoint_classes[class_index],
                "confidence": float(confidence[index].item()),
            })
    return predictions


def evaluate(args):
    started = time.monotonic()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    candidates = read_candidate_manifest(args.manifest)
    classes = sorted({row["plantvillage_class"] for row in candidates})
    class_to_index = {name: index for index, name in enumerate(classes)}
    for name in classes:
        if not any(row["plantvillage_class"] == name for row in candidates):
            raise ValueError(f"No candidate support for mapped class {name!r}")

    image_size = int(config["image_size"])
    transform = transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    loader = DataLoader(
        PlantDocDataset(candidates, class_to_index, transform),
        batch_size=args.batch_size or int(config["batch_size"]),
        shuffle=False,
        num_workers=int(config["workers"]),
    )
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = output_dir.resolve()
    checkpoint_dir = args.checkpoint_dir
    result = {
        "dataset": "PlantDoc",
        "evaluation": "strict 38-way argmax; predictions outside mapped test labels are incorrect",
        "seed": 42,
        "device": str(device),
        "image_size": image_size,
        "preprocessing": (
            "Resize to image_size + 32, center crop to image_size, RGB, "
            "ImageNet mean/std normalization"
        ),
        "candidate_manifest": portable_path(args.manifest, ROOT),
        "candidate_count": len(candidates),
        "mapped_target_classes": classes,
        "class_support": dict(sorted(Counter(
            row["plantvillage_class"] for row in candidates
        ).items())),
        "temperature_telemetry": "unavailable (powermetrics requires root)",
        "experiments": {},
    }
    plantvillage_classes = sorted({
        row["class"]
        for row in csv.DictReader(
            Path(config["plantvillage"]["manifest"]).open(
                newline="", encoding="utf-8"
            )
        )
    })
    mapped_index = {name: index for index, name in enumerate(classes)}
    manifest_hash = sha256_file(args.manifest)
    result["candidate_manifest_sha256"] = manifest_hash
    per_class_rows = []
    prediction_rows = []
    confusion_rows = []

    for experiment in tqdm(
        EXPERIMENTS,
        desc="PlantDoc pathways",
        unit="model",
        postfix={"device": str(device), "temp": TEMPERATURE_STATUS},
    ):
        model, checkpoint_path = load_model(
            experiment,
            len(plantvillage_classes),
            plantvillage_classes,
            device,
            checkpoint_dir,
        )
        batch_predictions = infer(model, loader, device, plantvillage_classes)
        true_indices = [row["true_index"] for row in batch_predictions]
        predicted_indices = [
            mapped_index.get(row["predicted_class"], len(classes))
            for row in batch_predictions
        ]
        metrics = summarize_predictions(classes, true_indices, predicted_indices)
        result["experiments"][experiment] = {
            "checkpoint": portable_path(checkpoint_path, ROOT),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "metrics": metrics,
        }

        for class_name, scores in metrics["per_class"].items():
            if class_name == "outside_mapped_labels":
                continue
            per_class_rows.append({
                "experiment": experiment,
                "class": class_name,
                **scores,
            })
        label_names = metrics["confusion_matrix_labels"]
        for true_index, true_name in enumerate(label_names[:-1]):
            for predicted_index, predicted_name in enumerate(label_names):
                confusion_rows.append({
                    "experiment": experiment,
                    "true_class": true_name,
                    "predicted_class": predicted_name,
                    "count": metrics["confusion_matrix"][true_index][predicted_index],
                })
        for row, prediction in zip(candidates, batch_predictions):
            prediction_rows.append({
                "experiment": experiment,
                "path": row["path"],
                "true_class": row["plantvillage_class"],
                "predicted_class": prediction["predicted_class"],
                "prediction_within_mapped_classes": (
                    prediction["predicted_class"] in mapped_index
                ),
                "correct_38_way": (
                    prediction["predicted_class"] == row["plantvillage_class"]
                ),
                "top1_confidence": prediction["confidence"],
                "manifest_sha256": row["sha256"],
            })
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    elapsed = time.monotonic() - started
    result["elapsed_seconds"] = elapsed
    result["runtime_seconds_per_model"] = elapsed / len(EXPERIMENTS)
    result_path = output_dir / "plantdoc_external_evaluation_seed_42.json"
    result_path.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )

    with (output_dir / "plantdoc_external_metrics_seed_42.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = [
            "experiment", "sample_count", "accuracy", "balanced_accuracy",
            "macro_precision", "macro_recall", "macro_f1",
            "predictions_outside_mapped_label_count",
            "predictions_outside_mapped_label_fraction",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for experiment in EXPERIMENTS:
            metrics = result["experiments"][experiment]["metrics"]
            writer.writerow({
                "experiment": experiment,
                **{field: metrics[field] for field in fields[1:]},
            })
    with (output_dir / "plantdoc_external_per_class_seed_42.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "experiment", "class", "precision", "recall", "f1", "support"
            ],
        )
        writer.writeheader()
        writer.writerows(per_class_rows)
    with (output_dir / "plantdoc_external_confusion_seed_42.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["experiment", "true_class", "predicted_class", "count"],
        )
        writer.writeheader()
        writer.writerows(confusion_rows)
    with (output_dir / "plantdoc_external_predictions_seed_42.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)

    report_lines = [
        "# PlantDoc External Evaluation — Seed 42",
        "",
        "- Checkpoints were trained and selected using PlantVillage only.",
        "- PlantDoc was used only for this external evaluation; no fitting or model selection occurred.",
        f"- Audited candidates: {len(candidates)} images across {len(classes)} mapped classes.",
        "- Metric: strict full 38-way checkpoint argmax. Predictions in the 23 unmapped PlantVillage classes count as incorrect.",
        "- Balanced accuracy and macro precision/recall/F1 average over the 15 mapped true classes.",
        "- The external candidate set is small and imbalanced; it does not cover all PlantVillage classes.",
        "- Results are single-seed and descriptive; they are not a claim of field-wide generalization.",
        "- The primary PlantVillage split caveat and PlantDoc source-image rights caveat remain.",
        f"- Device: {device}; elapsed for all four checkpoints: {elapsed:.1f} seconds.",
        "- Temperature telemetry unavailable because macOS powermetrics requires root access.",
        "",
        "| Pathway | Accuracy (38-way) | Balanced accuracy | Macro-F1 | Outside mapped-label predictions |",
        "|---|---:|---:|---:|---:|",
    ]
    for experiment in EXPERIMENTS:
        metrics = result["experiments"][experiment]["metrics"]
        lines = [
            f"{experiment}",
            f"{metrics['accuracy']:.4f}",
            f"{metrics['balanced_accuracy']:.4f}",
            f"{metrics['macro_f1']:.4f}",
            f"{metrics['predictions_outside_mapped_label_count']}/"
            f"{metrics['sample_count']}",
        ]
        report_lines.append("| " + " | ".join(lines) + " |")
    report_lines.extend([
        "",
        "## Per-class metrics",
        "",
        "| Pathway | PlantVillage class | Support | Precision | Recall | F1 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in per_class_rows:
        report_lines.append(
            f"| {row['experiment']} | {row['class']} | {row['support']} "
            f"| {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |"
        )
    report_lines.extend([
        "",
        "## Interpretation",
        "",
        "These metrics estimate performance on the mapped, duplicate-screened subset only. "
        "Unequal class support, 15-class coverage, small per-class counts, and possible "
        "annotation ambiguity limit comparisons. This external set did not influence "
        "training, checkpoint selection, or hyperparameter decisions.",
    ])
    (output_dir / "plantdoc_external_evaluation_seed_42.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "device": str(device),
        "elapsed_seconds": elapsed,
        "candidate_count": len(candidates),
        "class_count": len(classes),
        "experiments": {
            experiment: result["experiments"][experiment]["metrics"]
            for experiment in EXPERIMENTS
        },
        "report": str(output_dir / "plantdoc_external_evaluation_seed_42.md"),
    }, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/experiments/ab_baseline.yaml"
    )
    parser.add_argument(
        "--manifest", type=Path,
        default=ROOT / "reports/plantdoc/external_test_candidate_manifest.csv",
    )
    parser.add_argument(
        "--checkpoint-dir", type=Path, default=ROOT / "experiments/checkpoints"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "reports/plantdoc"
    )
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
