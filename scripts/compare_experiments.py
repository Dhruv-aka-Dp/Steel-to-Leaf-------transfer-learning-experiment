#!/usr/bin/env python3
"""Compare saved full-run A/B reports and create publication-ready plots."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports/metrics"
FIGURES = ROOT / "reports/figures"


def load_report(experiment: str) -> dict:
    path = RESULTS / f"experiment_{experiment}_seed_42.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["experiment"] != experiment or report["seed"] != 42:
        raise ValueError(f"Unexpected report identity in {path}")
    if len(report["test"]["per_class"]) != 38:
        raise ValueError(f"Expected 38 classes in {path}")
    return report


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    a, b = load_report("A"), load_report("B")
    metric_names = [
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("macro_precision", "Macro precision"),
        ("macro_recall", "Macro recall"),
        ("macro_f1", "Macro-F1"),
    ]

    classes = sorted(a["test"]["per_class"])
    summary = {
        "comparison": "A (random initialization) vs B (ImageNet initialization)",
        "seed": 42,
        "test_count": sum(item["support"] for item in a["test"]["per_class"].values()),
        "confusion_matrix_class_order": classes,
        "experiments": {},
        "difference_B_minus_A": {},
    }
    for label, report in (("A", a), ("B", b)):
        summary["experiments"][label] = {
            "initialization": report["initialization"],
            "device": report["device"],
            "epochs_completed": report["epochs_completed"],
            "best_validation_macro_f1": max(
                epoch["validation"]["macro_f1"] for epoch in report["history"]
            ),
            "best_validation_epoch": max(
                report["history"], key=lambda epoch: epoch["validation"]["macro_f1"]
            )["epoch"],
            "test": {
                key: report["test"][key]
                for key, _ in metric_names
            },
        }
    for key, _ in metric_names:
        summary["difference_B_minus_A"][key] = b["test"][key] - a["test"][key]

    (RESULTS / "experiment_A_vs_B_seed_42.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    labels = [label for _, label in metric_names]
    values_a = [a["test"][key] for key, _ in metric_names]
    values_b = [b["test"][key] for key, _ in metric_names]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 6))
    bars_a = ax.bar(x - width / 2, values_a, width, label="A · Random", color="#4472C4")
    bars_b = ax.bar(x + width / 2, values_b, width, label="B · ImageNet", color="#ED7D31")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("PlantVillage test metrics (seed 42)")
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    ax.bar_label(bars_a, fmt="%.3f", padding=3, fontsize=8)
    ax.bar_label(bars_b, fmt="%.3f", padding=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "experiment_A_vs_B_overall_metrics.png", dpi=180)
    plt.close(fig)

    rows = []
    for class_index, class_name in enumerate(classes, start=1):
        ma = a["test"]["per_class"][class_name]
        mb = b["test"]["per_class"][class_name]
        rows.append({
            "confusion_matrix_index_1_based": class_index,
            "class": class_name,
            "support_A": int(ma["support"]),
            "support_B": int(mb["support"]),
            "precision_A": ma["precision"],
            "precision_B": mb["precision"],
            "delta_precision_B_minus_A": mb["precision"] - ma["precision"],
            "recall_A": ma["recall"],
            "recall_B": mb["recall"],
            "delta_recall_B_minus_A": mb["recall"] - ma["recall"],
            "f1_A": ma["f1-score"],
            "f1_B": mb["f1-score"],
            "delta_f1_B_minus_A": mb["f1-score"] - ma["f1-score"],
        })

    csv_path = RESULTS / "experiment_A_vs_B_per_class_seed_42.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    sorted_rows = sorted(rows, key=lambda row: row["delta_f1_B_minus_A"])
    names = [row["class"].replace("___", " · ") for row in sorted_rows]
    f1_a = [row["f1_A"] for row in sorted_rows]
    f1_b = [row["f1_B"] for row in sorted_rows]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(13, 14))
    ax.barh(y - 0.19, f1_a, height=0.36, label="A · Random", color="#4472C4")
    ax.barh(y + 0.19, f1_b, height=0.36, label="B · ImageNet", color="#ED7D31")
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1-score")
    ax.set_title("PlantVillage per-class test F1 (sorted by B − A)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "experiment_A_vs_B_per_class_f1.png", dpi=180)
    plt.close(fig)

    deltas = [row["delta_f1_B_minus_A"] for row in sorted_rows]
    colors = ["#2E8B57" if value >= 0 else "#C00000" for value in deltas]
    fig, ax = plt.subplots(figsize=(13, 14))
    ax.barh(y, deltas, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlabel("Change in F1 (B − A)")
    ax.set_title("Per-class F1 change with ImageNet initialization")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "experiment_A_vs_B_per_class_f1_delta.png", dpi=180)
    plt.close(fig)

    matrices = []
    for report in (a, b):
        matrix = np.asarray(report["test"]["confusion_matrix"], dtype=float)
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrices.append(np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0))
    fig, axes = plt.subplots(
        1, 3, figsize=(24, 8), gridspec_kw={"width_ratios": [1, 1, 1]},
        constrained_layout=True,
    )
    for ax, matrix, title in zip(axes[:2], matrices, ("A · Random", "B · ImageNet")):
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
        ax.set_title(title)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_xticks(range(len(classes)), range(1, len(classes) + 1), fontsize=6)
        ax.set_yticks(range(len(classes)), range(1, len(classes) + 1), fontsize=6)
    delta_matrix = matrices[1] - matrices[0]
    image = axes[2].imshow(delta_matrix, vmin=-1, vmax=1, cmap="coolwarm", interpolation="nearest")
    axes[2].set_title("B − A (row-normalized)")
    axes[2].set_xlabel("Predicted class")
    axes[2].set_ylabel("True class")
    axes[2].set_xticks(range(len(classes)), range(1, len(classes) + 1), fontsize=6)
    axes[2].set_yticks(range(len(classes)), range(1, len(classes) + 1), fontsize=6)
    fig.colorbar(image, ax=axes[:2], shrink=0.75, label="Proportion of true class")
    fig.colorbar(axes[2].images[0], ax=axes[2], shrink=0.75, label="Difference")
    fig.suptitle("PlantVillage test confusion matrices; numeric axes map to sorted class list in CSV", y=1.02)
    fig.savefig(FIGURES / "experiment_A_vs_B_confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("Saved comparison JSON:", RESULTS / "experiment_A_vs_B_seed_42.json")
    print("Saved per-class table:", csv_path)
    for path in sorted(FIGURES.glob("experiment_A_vs_B_*.png")):
        print(f"Saved plot: {path} ({path.stat().st_size:,} bytes)")
    print("Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
