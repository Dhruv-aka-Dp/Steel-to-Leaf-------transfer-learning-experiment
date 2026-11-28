#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

bash "$ROOT/scripts/acquire_plantdoc.sh"
mkdir -p -- "$ROOT/experiments/logs"
LOG="$ROOT/experiments/logs/plantdoc_audit_$(date +%Y%m%d_%H%M%S).log"
PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  "$ROOT/.venv/bin/python" "$ROOT/scripts/audit_plantdoc.py" 2>&1 | tee "$LOG"
