#!/usr/bin/env python3
"""Validate and summarize the seed-42 PlantVillage few-shot matrix."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from scripts._paths import portable_path
else:
    from _paths import portable_path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ("A", "B", "C1", "C2")
SHOT_SIZES = (10, 25, 50, 100)
METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
)


def load_results(
    results_dir: Path,
    seed: int,
    experiments: tuple[str, ...],
) -> list[dict]:
    records = []
    expected_classes = None
    expected_support = None
    expected_test_count = None
    for experiment in experiments:
        for shots in SHOT_SIZES:
            path = results_dir / (
                f"fewshot_{experiment}_{shots}perclass_seed_{seed}.json"
            )
            if not path.is_file():
                raise FileNotFoundError(f"Missing few-shot result: {path}")
            result = json.loads(path.read_text(encoding="utf-8"))
            test = result["test"]
            classes = sorted(test["per_class"])
            support = {
                name: int(test["per_class"][name]["support"])
                for name in classes
            }
            if expected_classes is None:
                expected_classes = classes
                expected_support = support
                expected_test_count = sum(support.values())
            if classes != expected_classes:
                raise ValueError(f"Class set differs in {path}")
            if support != expected_support:
                raise ValueError(f"Per-class test support differs in {path}")
            if sum(support.values()) != expected_test_count:
                raise ValueError(f"Test count differs in {path}")
            if result["samples_per_class"] != shots:
                raise ValueError(f"Shot count metadata mismatch in {path}")
            records.append({
                "path": path,
                "result": result,
                "test": test,
                "classes": classes,
                "support": support,
            })
    return records


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_outputs(
    records: list[dict],
    output_dir: Path,
    seed: int,
    experiments: tuple[str, ...],
) -> dict:
    classes = records[0]["classes"]
    overall_rows = []
    per_class_rows = []
    by_key = {}
    for record in records:
        result = record["result"]
        test = record["test"]
        key = (result["experiment"], int(result["samples_per_class"]))
        by_key[key] = record
        overall = {
            "experiment": result["experiment"],
            "initialization": result["initialization"],
            "seed": result["seed"],
            "samples_per_class": result["samples_per_class"],
            "training_count": result["selected_training_count"],
            "epochs_completed": result["epochs_completed"],
            "best_validation_macro_f1": result["best_validation_macro_f1"],
            "test_count": sum(record["support"].values()),
        }
        overall.update({metric: test[metric] for metric in METRICS})
        overall_rows.append(overall)
        for class_name in classes:
            class_metrics = test["per_class"][class_name]
            per_class_rows.append({
                "experiment": result["experiment"],
                "initialization": result["initialization"],
                "seed": result["seed"],
                "samples_per_class": result["samples_per_class"],
                "class": class_name,
                "support": class_metrics["support"],
                "precision": class_metrics["precision"],
                "recall": class_metrics["recall"],
                "f1": class_metrics["f1-score"],
            })

    overall_rows.sort(key=lambda row: (
        row["samples_per_class"], experiments.index(row["experiment"])
    ))
    per_class_rows.sort(key=lambda row: (
        row["samples_per_class"],
        experiments.index(row["experiment"]),
        row["class"],
    ))
    output_dir.mkdir(parents=True, exist_ok=True)
    subset_tag = "" if experiments == EXPERIMENTS else f"{''.join(experiments)}_"
    overall_csv = output_dir / f"fewshot_{subset_tag}overall_metrics_seed_{seed}.csv"
    per_class_csv = output_dir / f"fewshot_{subset_tag}per_class_metrics_seed_{seed}.csv"
    write_csv(overall_csv, list(overall_rows[0]), overall_rows)
    write_csv(per_class_csv, list(per_class_rows[0]), per_class_rows)

    contrasts = {}
    for shots in SHOT_SIZES:
        rows = {}
        for experiment in experiments:
            rows[experiment] = by_key[(experiment, shots)]["test"]["macro_f1"]
        contrast = {"macro_f1_by_experiment": rows}
        if {"A", "B"} <= set(rows):
            contrast["imagenet_effect_without_steel_B_minus_A"] = rows["B"] - rows["A"]
        if {"C1", "C2"} <= set(rows):
            contrast["imagenet_effect_with_steel_C2_minus_C1"] = rows["C2"] - rows["C1"]
        if {"A", "C1"} <= set(rows):
            contrast["steel_effect_from_random_C1_minus_A"] = rows["C1"] - rows["A"]
        if {"B", "C2"} <= set(rows):
            contrast["steel_effect_from_imagenet_C2_minus_B"] = rows["C2"] - rows["B"]
        contrasts[str(shots)] = contrast
    summary = {
        "seed": seed,
        "class_order": classes,
        "test_count": sum(records[0]["support"].values()),
        "per_class_test_support": records[0]["support"],
        "samples_per_class": list(SHOT_SIZES),
        "experiments": list(experiments),
        "overall_metrics_csv": portable_path(overall_csv, ROOT),
        "per_class_metrics_csv": portable_path(per_class_csv, ROOT),
        "contrasts": contrasts,
        "interpretation": (
            "Single-seed exploratory few-shot results on the original PlantVillage "
            "split; inherit the documented fallback leaf-group overlap caveat."
        ),
    }
    summary_path = output_dir / f"fewshot_{subset_tag}comparison_seed_{seed}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    figure_dir = ROOT / "reports/figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plot_prefix = f"fewshot_{subset_tag}"
    plot_macro_f1(
        by_key, experiments,
        figure_dir / f"{plot_prefix}macro_f1_seed_{seed}.png",
    )
    plot_accuracy(
        by_key, experiments,
        figure_dir / f"{plot_prefix}accuracy_seed_{seed}.png",
    )
    plot_per_class(
        by_key, classes, experiments,
        figure_dir / f"{plot_prefix}per_class_f1_seed_{seed}.png",
    )
    return summary


def plot_macro_f1(by_key: dict, experiments: tuple[str, ...], path: Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 5))
    for experiment in experiments:
        values = [
            by_key[(experiment, shots)]["test"]["macro_f1"]
            for shots in SHOT_SIZES
        ]
        axis.plot(SHOT_SIZES, values, marker="o", linewidth=2, label=experiment)
    axis.set_xscale("log")
    axis.set_xticks(SHOT_SIZES, labels=[str(value) for value in SHOT_SIZES])
    axis.set_xlabel("Training images per class")
    axis.set_ylabel("PlantVillage test macro-F1")
    axis.set_ylim(0, 1)
    axis.grid(True, alpha=0.25)
    axis.legend(title="Pathway")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_accuracy(by_key: dict, experiments: tuple[str, ...], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    for axis, metric, title in (
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "balanced_accuracy", "Balanced accuracy"),
    ):
        for experiment in experiments:
            values = [
                by_key[(experiment, shots)]["test"][metric]
                for shots in SHOT_SIZES
            ]
            axis.plot(SHOT_SIZES, values, marker="o", linewidth=2, label=experiment)
        axis.set_xscale("log")
        axis.set_xticks(SHOT_SIZES, labels=[str(value) for value in SHOT_SIZES])
        axis.set_title(title)
        axis.set_xlabel("Training images per class")
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel("PlantVillage test score")
    axes[0].set_ylim(0, 1)
    axes[1].legend(title="Pathway")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_per_class(
    by_key: dict,
    classes: list[str],
    experiments: tuple[str, ...],
    path: Path,
) -> None:
    row_keys = [
        (experiment, shots)
        for shots in SHOT_SIZES
        for experiment in experiments
    ]
    matrix = np.array([
        [
            by_key[(experiment, shots)]["test"]["per_class"][class_name]["f1-score"]
            for class_name in classes
        ]
        for experiment, shots in row_keys
    ])
    fig_height = max(6, len(row_keys) * 0.28)
    fig, axis = plt.subplots(figsize=(13, fig_height))
    image = axis.imshow(matrix, aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap="viridis")
    axis.set_yticks(
        range(len(row_keys)),
        labels=[f"{experiment} · {shots}/class" for experiment, shots in row_keys],
    )
    axis.set_xticks(range(len(classes)), labels=classes, rotation=90, fontsize=6)
    axis.set_title("PlantVillage per-class test F1 by pathway and shot count")
    fig.colorbar(image, ax=axis, label="F1")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "reports/metrics")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/metrics")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=EXPERIMENTS,
        default=list(EXPERIMENTS),
    )
    args = parser.parse_args()
    experiments = tuple(args.experiments)
    records = load_results(args.results_dir, args.seed, experiments)
    summary = build_outputs(records, args.output_dir, args.seed, experiments)
    print(f"Validated {len(records)} runs, {len(summary['class_order'])} classes, "
          f"{summary['test_count']} test images")
    subset_tag = "" if experiments == EXPERIMENTS else f"{''.join(experiments)}_"
    print(f"Summary: {args.output_dir / f'fewshot_{subset_tag}comparison_seed_{args.seed}.json'}")
    for shots, contrast in summary["contrasts"].items():
        scores = " ".join(
            f"{experiment}={contrast['macro_f1_by_experiment'][experiment]:.6f}"
            for experiment in experiments
        )
        print(
            f"{shots}/class: {scores}"
        )


if __name__ == "__main__":
    main()
