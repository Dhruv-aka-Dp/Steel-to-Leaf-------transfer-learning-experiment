#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="$ROOT/.venv/bin/python"
CONFIG="$ROOT/configs/experiments/few_shot.yaml"
SOURCE="$ROOT/experiments/checkpoints/experiment_C2_steel_seed_42.pt"

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: project interpreter not found: $PYTHON" >&2
    exit 2
fi
if [[ ! -f "$SOURCE" ]]; then
    echo "ERROR: C2 source checkpoint not found: $SOURCE" >&2
    exit 2
fi

shots_list=(10 25 50 100)
for index in "${!shots_list[@]}"; do
    shots="${shots_list[$index]}"
    run=$((index + 1))
    checkpoint="$ROOT/experiments/checkpoints/fewshot_C2_${shots}perclass_seed_42.pt"
    result="$ROOT/reports/metrics/fewshot_C2_${shots}perclass_seed_42.json"
    log="$ROOT/experiments/logs/fewshot_C2_${shots}perclass_seed_42.log"

    if [[ -f "$checkpoint" && -f "$result" ]]; then
        echo "[$run/4] Already complete; skipping C2, ${shots}/class"
        continue
    fi
    if [[ -e "$checkpoint" || -e "$result" ]]; then
        echo "ERROR: partial output exists for C2, ${shots}/class." >&2
        echo "Checkpoint: $checkpoint" >&2
        echo "Result: $result" >&2
        exit 2
    fi

    echo "[$run/4] Starting C2, ${shots}/class — $(date)"
    PYTHONUNBUFFERED=1 "$PYTHON" -m src.steel_to_leaf.train_fewshot \
        --config "$CONFIG" \
        --experiment C2 \
        --shots "$shots" 2>&1 | tee "$log"

    if [[ ! -f "$checkpoint" || ! -f "$result" ]]; then
        echo "ERROR: C2, ${shots}/class ended without both required outputs." >&2
        exit 2
    fi
    echo "[$run/4] Verified C2, ${shots}/class — $(date)"
done

echo "C2 few-shot runs complete and verified."
