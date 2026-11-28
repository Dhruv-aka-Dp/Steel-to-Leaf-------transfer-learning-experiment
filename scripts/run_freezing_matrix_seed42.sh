#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON="$ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: project interpreter not found: $PYTHON" >&2
    exit 2
fi

experiments=(A B C1 C2)
variants=(linear_probe layer4)
total=$((${#experiments[@]} * ${#variants[@]}))
run=0
mkdir -p experiments/logs
echo "Device: $("$PYTHON" -c 'import torch; print("MPS" if torch.backends.mps.is_available() else "CPU")')"
echo "Temperature: unavailable; powermetrics requires superuser access (not using sudo)."

for experiment in "${experiments[@]}"; do
    for variant in "${variants[@]}"; do
        run=$((run + 1))
        checkpoint="$ROOT/experiments/checkpoints/freeze_${experiment}_${variant}_seed_42.pt"
        result="$ROOT/reports/metrics/freeze_${experiment}_${variant}_seed_42.json"
        log="$ROOT/experiments/logs/freeze_${experiment}_${variant}_seed_42.log"
        if [[ -f "$checkpoint" && -f "$result" ]]; then
            echo "[$run/$total] Already complete; skipping $experiment/$variant"
            continue
        fi
        if [[ -e "$checkpoint" || -e "$result" ]]; then
            echo "ERROR: partial output exists for $experiment/$variant." >&2
            echo "Checkpoint: $checkpoint" >&2
            echo "Result: $result" >&2
            exit 2
        fi
        echo "[$run/$total] Starting $experiment/$variant — $(date)"
        PYTHONUNBUFFERED=1 "$PYTHON" -m src.steel_to_leaf.train_freezing \
            --experiment "$experiment" \
            --variant "$variant" 2>&1 | tee "$log"
        if [[ ! -f "$checkpoint" || ! -f "$result" ]]; then
            echo "ERROR: missing expected output for $experiment/$variant." >&2
            exit 2
        fi
        echo "[$run/$total] Verified $experiment/$variant — $(date)"
    done
done

echo "Freezing matrix complete: $total runs checked."
"$PYTHON" scripts/compare_freezing.py
