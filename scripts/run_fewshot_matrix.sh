#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="$ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: project interpreter not found: $PYTHON" >&2
    exit 2
fi

CONFIG="$ROOT/configs/experiments/few_shot.yaml"
LOG_DIR="$ROOT/experiments/logs"
mkdir -p "$LOG_DIR"

experiments=(A B C1 C2)
shot_sizes=(10 25 50 100)
total=$((${#experiments[@]} * ${#shot_sizes[@]}))
run=0

for experiment in "${experiments[@]}"; do
    for shots in "${shot_sizes[@]}"; do
        run=$((run + 1))
        checkpoint="$ROOT/experiments/checkpoints/fewshot_${experiment}_${shots}perclass_seed_42.pt"
        result="$ROOT/reports/metrics/fewshot_${experiment}_${shots}perclass_seed_42.json"
        log="$LOG_DIR/fewshot_${experiment}_${shots}perclass_seed_42.log"

        if [[ -f "$checkpoint" && -f "$result" ]]; then
            echo "[$run/$total] Already complete; skipping $experiment, ${shots}/class"
            continue
        fi
        if [[ -e "$checkpoint" || -e "$result" ]]; then
            echo "ERROR: partial output exists for $experiment, ${shots}/class." >&2
            echo "Checkpoint: $checkpoint" >&2
            echo "Result: $result" >&2
            exit 2
        fi

        echo "[$run/$total] Starting $experiment, ${shots}/class — $(date)"
        PYTHONUNBUFFERED=1 "$PYTHON" -m src.steel_to_leaf.train_fewshot \
            --config "$CONFIG" \
            --experiment "$experiment" \
            --shots "$shots" 2>&1 | tee "$log"
        echo "[$run/$total] Finished $experiment, ${shots}/class — $(date)"
    done
done

echo "Few-shot matrix complete: $total runs checked."
"$PYTHON" "$ROOT/scripts/compare_fewshot.py"
