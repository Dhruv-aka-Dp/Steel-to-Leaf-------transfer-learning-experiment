#!/usr/bin/env python3
"""Compare frozen-feature experiments with existing full-fine-tuning baselines."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path.cwd()
    result_dir = root / "reports/metrics"
    figure_dir = root / "reports/figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    experiments = ("A", "B", "C1", "C2")
    variants = ("full_finetune", "linear_probe", "layer4")
    rows = []

    for experiment in experiments:
        baseline_path = result_dir / f"experiment_{experiment}_seed_42.json"
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        target = baseline["test"] if "test" in baseline else baseline["target"]["test"]
        rows.append({
            "experiment": experiment,
            "variant": "full_finetune",
            "initialization": {
                "A": "random", "B": "ImageNet",
                "C1": "NEU-CLS from random", "C2": "NEU-CLS from ImageNet",
            }[experiment],
            "accuracy": target["accuracy"],
            "balanced_accuracy": target["balanced_accuracy"],
            "macro_f1": target["macro_f1"],
            "checkpoint": baseline.get("checkpoint", baseline.get("target", {}).get("checkpoint", "")),
        })
        for variant in variants[1:]:
            path = result_dir / f"freeze_{experiment}_{variant}_seed_42.json"
            result = json.loads(path.read_text(encoding="utf-8"))
            rows.append({
                "experiment": experiment,
                "variant": variant,
                "initialization": result["initialization"],
                "accuracy": result["test"]["accuracy"],
                "balanced_accuracy": result["test"]["balanced_accuracy"],
                "macro_f1": result["test"]["macro_f1"],
                "checkpoint": result["checkpoint"],
            })

    output_csv = result_dir / "freezing_comparison_seed_42.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (result_dir / "freezing_comparison_seed_42.json").write_text(
        json.dumps({"seed": 42, "rows": rows}, indent=2) + "\n",
        encoding="utf-8",
    )

    x = np.arange(len(experiments))
    width = 0.24
    fig, axis = plt.subplots(figsize=(11, 6))
    for index, variant in enumerate(variants):
        values = [
            next(row["macro_f1"] for row in rows
                 if row["experiment"] == experiment and row["variant"] == variant)
            for experiment in experiments
        ]
        axis.bar(x + (index - 1) * width, values, width, label=variant.replace("_", " "))
    axis.set_xticks(x, experiments)
    axis.set_ylabel("PlantVillage test macro-F1")
    axis.set_ylim(0, 1)
    axis.set_title("Frozen features and layer4 fine-tuning — seed 42")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "freezing_comparison_seed_42.png", dpi=180)
    plt.close(fig)

    report_lines = [
        "# Frozen-Feature and Layer-Freezing Comparison — Seed 42",
        "",
        "## Protocol",
        "- Same PlantVillage manifest, augmentation, optimizer, batch size, seed and early-stopping rule as full fine-tuning.",
        "- `linear_probe`: freeze the complete backbone and train only the new 38-class classifier.",
        "- `layer4`: freeze stem and layers 1–3; train layer4 and the classifier.",
        "- A starts from seeded random weights, B from ImageNet, C1 from NEU-CLS/random, and C2 from NEU-CLS/ImageNet.",
        "- Best validation macro-F1 checkpoint is selected; test metrics are evaluated after selection.",
        "- Results are single-seed and retain the original PlantVillage split caveat.",
        "",
        "## Results",
        "| Pathway | Initialization | Full fine-tune | Frozen linear probe | Train layer4 + classifier |",
        "|---|---|---:|---:|---:|",
    ]
    for experiment in experiments:
        values = {
            row["variant"]: row["macro_f1"] for row in rows
            if row["experiment"] == experiment
        }
        report_lines.append(
            f"| {experiment} | {values['initialization'] if 'initialization' in values else next(r['initialization'] for r in rows if r['experiment']==experiment)} "
            f"| {values['full_finetune']:.6f} | {values['linear_probe']:.6f} | {values['layer4']:.6f} |"
        )
    report_lines.extend([
        "",
        "## Interpretation cautions",
        "- Linear-probe results assess the separability of frozen features, not end-to-end transfer performance.",
        "- Layer4-only fine-tuning tests whether adapting the final residual stage is sufficient; it does not isolate a single semantic feature.",
        "- The four pathways and two freezing strategies are compared on one seed; no variability or significance claims are supported.",
        "",
        "## Artifacts",
        "- `reports/metrics/freezing_comparison_seed_42.csv`",
        "- `reports/metrics/freezing_comparison_seed_42.json`",
        "- `reports/figures/freezing_comparison_seed_42.png`",
    ])
    (root / "reports/research/07_freezing_comparison_seed42.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print(f"Comparison written: {output_csv}")


if __name__ == "__main__":
    main()
