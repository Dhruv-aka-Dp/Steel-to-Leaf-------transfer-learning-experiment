#!/usr/bin/env python3
"""Compare saved A/B/C1/C2 seed-42 results and create figures and tables."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports/metrics"
FIGURES = ROOT / "reports/figures"
EXPERIMENTS = ("A", "B", "C1", "C2")
LABELS = {
    "A": "A · Random",
    "B": "B · ImageNet",
    "C1": "C1 · Random → Steel",
    "C2": "C2 · ImageNet → Steel",
}
COLORS = {"A": "#4472C4", "B": "#ED7D31", "C1": "#70AD47", "C2": "#8064A2"}
METRICS = (
    ("accuracy", "Accuracy"),
    ("balanced_accuracy", "Balanced accuracy"),
    ("macro_precision", "Macro precision"),
    ("macro_recall", "Macro recall"),
    ("macro_f1", "Macro-F1"),
)


def target_result(experiment: str) -> dict:
    path = RESULTS / f"experiment_{experiment}_seed_42.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["experiment"] != experiment or report["seed"] != 42:
        raise ValueError(f"Unexpected experiment or seed in {path}")
    target = dict(report.get("target", report))
    for key in ("experiment", "initialization", "seed", "device"):
        target.setdefault(key, report[key])
    return target


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    reports = {experiment: target_result(experiment) for experiment in EXPERIMENTS}
    classes = sorted(reports["A"]["test"]["per_class"])
    reference_support = {
        name: int(reports["A"]["test"]["per_class"][name]["support"])
        for name in classes
    }

    for experiment, report in reports.items():
        metrics = report["test"]
        if sorted(metrics["per_class"]) != classes:
            raise ValueError(f"Class inventory differs for {experiment}")
        support = {
            name: int(metrics["per_class"][name]["support"]) for name in classes
        }
        if support != reference_support:
            raise ValueError(f"Test class supports differ for {experiment}")
        matrix = metrics["confusion_matrix"]
        if len(matrix) != len(classes) or any(len(row) != len(classes) for row in matrix):
            raise ValueError(f"Unexpected confusion matrix shape for {experiment}")

    test_count = sum(reference_support.values())
    summary = {
        "comparison": "A/B/C1/C2 PlantVillage target test performance",
        "seed": 42,
        "test_count": test_count,
        "class_order": classes,
        "experiments": {},
        "contrasts": {
            "steel_effect_from_random_macro_f1_C1_minus_A":
                reports["C1"]["test"]["macro_f1"] - reports["A"]["test"]["macro_f1"],
            "steel_effect_from_imagenet_macro_f1_C2_minus_B":
                reports["C2"]["test"]["macro_f1"] - reports["B"]["test"]["macro_f1"],
            "imagenet_effect_without_steel_macro_f1_B_minus_A":
                reports["B"]["test"]["macro_f1"] - reports["A"]["test"]["macro_f1"],
            "imagenet_effect_with_steel_macro_f1_C2_minus_C1":
                reports["C2"]["test"]["macro_f1"] - reports["C1"]["test"]["macro_f1"],
        },
    }
    for experiment, report in reports.items():
        summary["experiments"][experiment] = {
            "label": LABELS[experiment],
            "initialization": report.get("initialization"),
            "device": report["device"],
            "target_epochs_completed": report.get("epochs_completed", len(report["history"])),
            "best_validation_macro_f1": max(
                item["validation"]["macro_f1"] for item in report["history"]
            ),
            "best_validation_epoch": max(
                report["history"], key=lambda item: item["validation"]["macro_f1"]
            )["epoch"],
            "test": {key: report["test"][key] for key, _ in METRICS},
        }

    summary_path = RESULTS / "four_pathway_comparison_seed_42.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    metric_csv = RESULTS / "four_pathway_overall_metrics_seed_42.csv"
    with metric_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "initialization", "seed", "test_count"] + [key for key, _ in METRICS])
        for experiment in EXPERIMENTS:
            report = reports[experiment]
            writer.writerow([
                experiment,
                report.get("initialization", ""),
                42,
                test_count,
                *[report["test"][key] for key, _ in METRICS],
            ])

    per_class_path = RESULTS / "four_pathway_per_class_metrics_seed_42.csv"
    with per_class_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["class", "support"]
        for experiment in EXPERIMENTS:
            fields.extend(
                f"{metric}_{experiment}"
                for metric in ("precision", "recall", "f1")
            )
        fields.extend(("delta_f1_C1_minus_A", "delta_f1_C2_minus_B"))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for class_name in classes:
            row = {
                "class": class_name,
                "support": reference_support[class_name],
            }
            for experiment in EXPERIMENTS:
                scores = reports[experiment]["test"]["per_class"][class_name]
                row[f"precision_{experiment}"] = scores["precision"]
                row[f"recall_{experiment}"] = scores["recall"]
                row[f"f1_{experiment}"] = scores["f1-score"]
            row["delta_f1_C1_minus_A"] = (
                row["f1_C1"] - row["f1_A"]
            )
            row["delta_f1_C2_minus_B"] = (
                row["f1_C2"] - row["f1_B"]
            )
            writer.writerow(row)

    metric_labels = [label for _, label in METRICS]
    x = np.arange(len(METRICS))
    width = 0.19
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for index, experiment in enumerate(EXPERIMENTS):
        values = [reports[experiment]["test"][key] for key, _ in METRICS]
        bars = ax.bar(
            x + (index - 1.5) * width,
            values,
            width,
            label=LABELS[experiment],
            color=COLORS[experiment],
        )
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7, rotation=90)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("PlantVillage test metrics by initialization/pretraining pathway (seed 42)")
    ax.set_xticks(x, metric_labels, rotation=12, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "four_pathway_overall_metrics_seed_42.png", dpi=180)
    plt.close(fig)

    per_class = {
        experiment: [
            reports[experiment]["test"]["per_class"][class_name]["f1-score"]
            for class_name in classes
        ]
        for experiment in EXPERIMENTS
    }
    order = np.argsort(np.asarray(per_class["C1"]) - np.asarray(per_class["A"]))
    ordered_classes = [classes[index] for index in order]
    y = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(14, 15))
    for index, experiment in enumerate(EXPERIMENTS):
        values = [per_class[experiment][i] for i in order]
        ax.barh(
            y + (index - 1.5) * 0.19,
            values,
            height=0.18,
            label=LABELS[experiment],
            color=COLORS[experiment],
        )
    ax.set_yticks(y, [name.replace("___", " · ") for name in ordered_classes], fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1-score")
    ax.set_title("PlantVillage per-class test F1 (ordered by C1 − A)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "four_pathway_per_class_f1_seed_42.png", dpi=180)
    plt.close(fig)

    for contrast_name, left, right, title, filename in (
        ("C1_minus_A", "C1", "A", "Effect of steel pretraining from random initialization", "four_pathway_steel_effect_random_seed_42.png"),
        ("C2_minus_B", "C2", "B", "Effect of steel pretraining from ImageNet initialization", "four_pathway_steel_effect_imagenet_seed_42.png"),
    ):
        deltas = [
            reports[left]["test"]["per_class"][class_name]["f1-score"]
            - reports[right]["test"]["per_class"][class_name]["f1-score"]
            for class_name in classes
        ]
        order = np.argsort(deltas)
        names = [classes[index].replace("___", " · ") for index in order]
        ordered_deltas = [deltas[index] for index in order]
        colors = ["#2E8B57" if value >= 0 else "#C00000" for value in ordered_deltas]
        fig, ax = plt.subplots(figsize=(13, 14))
        ax.barh(np.arange(len(names)), ordered_deltas, color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(np.arange(len(names)), names, fontsize=8)
        ax.set_xlabel("Per-class F1 difference")
        ax.set_title(f"{title} ({left} − {right}; seed 42)")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIGURES / filename, dpi=180)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(15, 14), constrained_layout=True)
    last_image = None
    for ax, experiment in zip(axes.flat, EXPERIMENTS):
        matrix = np.asarray(reports[experiment]["test"]["confusion_matrix"], dtype=float)
        row_sums = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)
        last_image = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
        ax.set_title(LABELS[experiment])
        ax.set_xlabel("Predicted class index")
        ax.set_ylabel("True class index")
        ticks = np.arange(len(classes))
        ax.set_xticks(ticks, ticks + 1, fontsize=5)
        ax.set_yticks(ticks, ticks + 1, fontsize=5)
    fig.colorbar(last_image, ax=axes, shrink=0.8, label="Proportion of true class")
    fig.suptitle("PlantVillage row-normalized confusion matrices; index order is in comparison JSON")
    fig.savefig(FIGURES / "four_pathway_confusion_matrices_seed_42.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Verified common test support: {test_count} images, {len(classes)} classes")
    print(f"Wrote {summary_path}")
    print(f"Wrote {metric_csv}")
    print(f"Wrote {per_class_path}")
    for experiment in EXPERIMENTS:
        print(
            experiment,
            "macro_f1=",
            f"{reports[experiment]['test']['macro_f1']:.6f}",
            "accuracy=",
            f"{reports[experiment]['test']['accuracy']:.6f}",
        )
    print("Contrasts:", json.dumps(summary["contrasts"], indent=2))


if __name__ == "__main__":
    main()
