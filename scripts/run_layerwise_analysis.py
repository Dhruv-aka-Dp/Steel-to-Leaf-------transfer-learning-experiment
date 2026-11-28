#!/usr/bin/env python3
"""Summarize stratified PlantVillage test activations and pathway similarity."""

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18
from tqdm import tqdm

if __package__:
    from scripts._paths import portable_path
else:
    from _paths import portable_path

EXPERIMENTS = ("A", "B", "C1", "C2")
STAGES = ("stem", "layer1", "layer2", "layer3", "layer4")
PAIRS = tuple(
    (EXPERIMENTS[left], EXPERIMENTS[right])
    for left in range(len(EXPERIMENTS))
    for right in range(left + 1, len(EXPERIMENTS))
)
TEMPERATURE_STATUS = "N/A(root req.)"


class AnalysisDataset(Dataset):
    def __init__(self, rows, class_to_index, transform):
        self.rows = rows
        self.class_to_index = class_to_index
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        from PIL import Image

        with Image.open(row["path"]) as image:
            image = image.convert("RGB")
        return self.transform(image), self.class_to_index[row["class"]], row["path"]


def select_stratified_test_rows(rows, per_class, seed):
    grouped = {}
    for row in rows:
        if row["split"] == "test":
            grouped.setdefault(row["class"], []).append(row)
    if not grouped:
        raise ValueError("No test records found in the PlantVillage manifest.")
    selected = []
    for class_index, class_name in enumerate(sorted(grouped)):
        candidates = sorted(grouped[class_name], key=lambda row: row["path"])
        if len(candidates) < per_class:
            raise ValueError(
                f"Class {class_name!r} has {len(candidates)} test records; "
                f"{per_class} are required."
            )
        class_rng = random.Random(seed + class_index)
        selected.extend(class_rng.sample(candidates, per_class))
    return selected


def make_model(experiment, class_count, checkpoint_path, device):
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, class_count)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint has no model_state_dict: {checkpoint_path}")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to(device)
    return model


def effective_rank(features):
    centered = features.astype(np.float64, copy=False)
    centered = centered - centered.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    energy = singular_values ** 2
    total = energy.sum()
    if total <= 1e-12:
        return 0.0
    probabilities = energy[energy > 0] / total
    return float(np.exp(-(probabilities * np.log(probabilities)).sum()))


def linear_cka(left, right):
    left = left.astype(np.float64, copy=True)
    right = right.astype(np.float64, copy=True)
    left -= left.mean(axis=0, keepdims=True)
    right -= right.mean(axis=0, keepdims=True)
    gram_left = left @ left.T
    gram_right = right @ right.T
    denominator = np.linalg.norm(gram_left, ord="fro") * np.linalg.norm(
        gram_right, ord="fro"
    )
    if denominator <= 1e-12:
        return 0.0
    return float(np.sum(gram_left * gram_right) / denominator)


def activation_outputs(model, images):
    captured = {}
    handles = []
    modules = {
        "stem": model.maxpool,
        "layer1": model.layer1,
        "layer2": model.layer2,
        "layer3": model.layer3,
        "layer4": model.layer4,
    }

    def capture(name):
        def hook(_module, _inputs, output):
            captured[name] = output.detach()
        return hook

    for name, module in modules.items():
        handles.append(module.register_forward_hook(capture(name)))
    try:
        model(images)
    finally:
        for handle in handles:
            handle.remove()
    return captured


def analyze(args):
    root = Path.cwd()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest_path = Path(config["plantvillage"]["manifest"])
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        all_rows = list(csv.DictReader(handle))
    classes = sorted({row["class"] for row in all_rows})
    class_to_index = {name: index for index, name in enumerate(classes)}
    selected = select_stratified_test_rows(
        all_rows, per_class=args.per_class, seed=int(config["seed"])
    )

    eval_transform = transforms.Compose([
        transforms.Resize(int(config["image_size"]) + 32),
        transforms.CenterCrop(int(config["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    loader = DataLoader(
        AnalysisDataset(selected, class_to_index, eval_transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=int(config["workers"]),
    )
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    output_dir = root / "reports/layerwise"
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_out = output_dir / "stratified_test_sample_seed_42.csv"
    with manifest_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["class", "path"])
        writer.writeheader()
        writer.writerows(
            {
                "class": row["class"],
                "path": portable_path(row["path"], root),
            }
            for row in selected
        )

    representations = {
        experiment: {stage: [] for stage in STAGES}
        for experiment in EXPERIMENTS
    }
    sample_rows = []
    for experiment in tqdm(
        EXPERIMENTS,
        desc="Layer-wise models",
        unit="model",
        postfix={"device": str(device), "temp": TEMPERATURE_STATUS},
    ):
        model = make_model(
            experiment,
            len(classes),
            Path(f"experiments/checkpoints/experiment_{experiment}_seed_42.pt"),
            device,
        )
        with torch.inference_mode():
            for images, labels, paths in tqdm(
                loader,
                desc=f"{experiment} activations",
                leave=False,
                postfix={"temp": TEMPERATURE_STATUS},
            ):
                outputs = activation_outputs(model, images.to(device))
                batch_size = len(paths)
                for stage in STAGES:
                    values = outputs[stage]
                    pooled = values.mean(dim=(2, 3)).cpu().numpy()
                    representations[experiment][stage].append(pooled)
                    batch_stats = torch.stack(
                        (
                            values.mean(dim=(1, 2, 3)),
                            values.abs().mean(dim=(1, 2, 3)),
                            values.square().mean(dim=(1, 2, 3)).sqrt(),
                            (values.abs() < 1e-8).float().mean(dim=(1, 2, 3)),
                        ),
                        dim=1,
                    ).cpu().numpy()
                    for local_index in range(batch_size):
                        sample_rows.append({
                            "experiment": experiment,
                            "stage": stage,
                            "path": portable_path(paths[local_index], root),
                            "class": classes[int(labels[local_index])],
                            "mean_activation": float(batch_stats[local_index, 0]),
                            "mean_absolute_activation": float(batch_stats[local_index, 1]),
                            "rms_activation": float(batch_stats[local_index, 2]),
                            "zero_fraction": float(batch_stats[local_index, 3]),
                        })
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    pooled = {
        experiment: {
            stage: np.concatenate(representations[experiment][stage], axis=0)
            for stage in STAGES
        }
        for experiment in EXPERIMENTS
    }
    activation_summaries = []
    for experiment in EXPERIMENTS:
        for stage in STAGES:
            records = [
                row for row in sample_rows
                if row["experiment"] == experiment and row["stage"] == stage
            ]
            features = pooled[experiment][stage]
            activation_summaries.append({
                "experiment": experiment,
                "stage": stage,
                "sample_count": len(records),
                "feature_channels": int(features.shape[1]),
                "mean_activation": float(np.mean([r["mean_activation"] for r in records])),
                "mean_absolute_activation": float(
                    np.mean([r["mean_absolute_activation"] for r in records])
                ),
                "rms_activation": float(np.mean([r["rms_activation"] for r in records])),
                "zero_fraction": float(np.mean([r["zero_fraction"] for r in records])),
                "effective_rank": effective_rank(features),
            })

    cka_rows = []
    for stage in STAGES:
        for left, right in PAIRS:
            cka_rows.append({
                "stage": stage,
                "pair": f"{left}-{right}",
                "cka": linear_cka(pooled[left][stage], pooled[right][stage]),
                "sample_count": len(selected),
            })

    summary_path = output_dir / "activation_summary_seed_42.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(activation_summaries[0]))
        writer.writeheader()
        writer.writerows(activation_summaries)
    cka_path = output_dir / "cka_stratified_seed_42.csv"
    with cka_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cka_rows[0]))
        writer.writeheader()
        writer.writerows(cka_rows)
    sample_path = output_dir / "per_image_activation_summary_seed_42.csv"
    with sample_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sample_rows[0]))
        writer.writeheader()
        writer.writerows(sample_rows)

    freezing_rows = []
    for experiment in EXPERIMENTS:
        for variant in ("linear_probe", "layer4"):
            result_path = root / (
                f"reports/metrics/freeze_{experiment}_{variant}_seed_42.json"
            )
            result = json.loads(result_path.read_text(encoding="utf-8"))
            freezing_rows.append({
                "experiment": experiment,
                "variant": variant,
                "test_macro_f1": result["test"]["macro_f1"],
            })

    make_plots(activation_summaries, cka_rows, output_dir)
    report = make_report(
        activation_summaries, cka_rows, freezing_rows, len(selected), args.per_class
    )
    (output_dir / "layerwise_analysis_seed_42.md").write_text(
        report, encoding="utf-8"
    )
    metadata = {
        "seed": int(config["seed"]),
        "device": str(device),
        "temperature_telemetry": "unavailable (powermetrics requires root)",
        "manifest": str(manifest_path),
        "split": "test",
        "class_count": len(classes),
        "samples_per_class": args.per_class,
        "sample_count": len(selected),
        "experiments": list(EXPERIMENTS),
        "stages": list(STAGES),
        "methods": [
            "global average pooled stage features",
            "linear CKA",
            "activation magnitude",
            "zero fraction",
            "effective rank",
        ],
        "caveat": (
            "Single-seed exploratory analysis on the original PlantVillage split; "
            "does not establish causal feature provenance."
        ),
    }
    (output_dir / "summary_seed_42.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2), flush=True)


def make_plots(activation_summaries, cka_rows, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    experiments = list(EXPERIMENTS)
    x = np.arange(len(STAGES))
    width = 0.18
    for index, experiment in enumerate(experiments):
        values = [
            next(
                row["effective_rank"] for row in activation_summaries
                if row["experiment"] == experiment and row["stage"] == stage
            )
            for stage in STAGES
        ]
        axes[0].plot(x, values, marker="o", label=experiment)
    axes[0].set_xticks(x, STAGES)
    axes[0].set_ylabel("Effective rank (GAP feature vectors)")
    axes[0].set_title("Layer-wise feature dimensionality")
    axes[0].legend()

    for index, experiment in enumerate(experiments):
        values = [
            next(
                row["zero_fraction"] for row in activation_summaries
                if row["experiment"] == experiment and row["stage"] == stage
            )
            for stage in STAGES
        ]
        axes[1].plot(x, values, marker="o", label=experiment)
    axes[1].set_xticks(x, STAGES)
    axes[1].set_ylabel("Fraction of near-zero activations")
    axes[1].set_title("Activation sparsity by stage")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "activation_diagnostics_seed_42.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(STAGES), figsize=(20, 4.5))
    for axis, stage in zip(axes, STAGES):
        matrix = np.eye(len(EXPERIMENTS))
        for row in cka_rows:
            if row["stage"] != stage:
                continue
            left, right = row["pair"].split("-")
            i, j = EXPERIMENTS.index(left), EXPERIMENTS.index(right)
            matrix[i, j] = matrix[j, i] = row["cka"]
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
        axis.set_title(stage)
        axis.set_xticks(range(len(EXPERIMENTS)), EXPERIMENTS, rotation=45)
        axis.set_yticks(range(len(EXPERIMENTS)), EXPERIMENTS)
    fig.colorbar(image, ax=axes, fraction=0.025, pad=0.04, label="Linear CKA")
    fig.suptitle("Pathway similarity by representation stage — seed 42")
    fig.tight_layout()
    fig.savefig(output_dir / "stratified_cka_by_stage_seed_42.png", dpi=180)
    plt.close(fig)


def make_report(activation_summaries, cka_rows, freezing_rows, sample_count, per_class):
    lines = [
        "# Extended Layer-wise Representation Analysis — Seed 42",
        "",
        "## Protocol",
        f"- Stratified fixed-test subset: {per_class} images per class × 38 classes = {sample_count} images.",
        "- Same test images are forwarded through full-data checkpoints A, B, C1 and C2.",
        "- Stage features are globally average pooled; report effective rank, activation magnitude, RMS and near-zero fraction.",
        "- Linear CKA compares aligned pooled features between pathway pairs at each stage.",
        "- MPS is used when available; macOS temperature telemetry is unavailable without root access.",
        "- Results are descriptive, single-seed, and retain the original split caveat.",
        "",
        "## Activation summaries",
        "| Pathway | Stage | Effective rank | Mean absolute activation | RMS | Near-zero fraction |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in activation_summaries:
        lines.append(
            f"| {row['experiment']} | {row['stage']} | {row['effective_rank']:.2f} "
            f"| {row['mean_absolute_activation']:.5f} | {row['rms_activation']:.5f} "
            f"| {row['zero_fraction']:.4f} |"
        )
    lines.extend([
        "",
        "## CKA and freezing results",
        "| Stage | A-B | A-C1 | A-C2 | B-C1 | B-C2 | C1-C2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for stage in STAGES:
        values = {
            row["pair"]: row["cka"] for row in cka_rows if row["stage"] == stage
        }
        lines.append(
            f"| {stage} | {values['A-B']:.4f} | {values['A-C1']:.4f} "
            f"| {values['A-C2']:.4f} | {values['B-C1']:.4f} "
            f"| {values['B-C2']:.4f} | {values['C1-C2']:.4f} |"
        )
    lines.extend([
        "",
        "| Pathway | Frozen linear-probe macro-F1 | Layer4-only macro-F1 |",
        "|---|---:|---:|",
    ])
    for experiment in EXPERIMENTS:
        by_variant = {
            row["variant"]: row["test_macro_f1"]
            for row in freezing_rows if row["experiment"] == experiment
        }
        lines.append(
            f"| {experiment} | {by_variant['linear_probe']:.4f} "
            f"| {by_variant['layer4']:.4f} |"
        )
    lines.extend([
        "",
        "The linear-probe scores measure target-label separability of the frozen "
        "backbone; the layer4-only scores reflect adaptation of the final residual "
        "stage and head. Neither metric nor CKA assigns visual semantics to a "
        "channel or proves steel-feature provenance. Similarity values describe "
        "representations on this stratified test subset.",
        "",
        "## Figures",
        "![Effective rank and activation sparsity](activation_diagnostics_seed_42.png)",
        "",
        "![Stage-wise CKA](stratified_cka_by_stage_seed_42.png)",
        "",
        "## Machine-readable outputs",
        "- `activation_summary_seed_42.csv`",
        "- `cka_stratified_seed_42.csv`",
        "- `per_image_activation_summary_seed_42.csv`",
        "- `stratified_test_sample_seed_42.csv`",
        "- `summary_seed_42.json`",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/ab_baseline.yaml"))
    parser.add_argument("--per-class", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.per_class < 1 or args.batch_size < 1:
        parser.error("--per-class and --batch-size must be positive.")
    analyze(args)


if __name__ == "__main__":
    main()
