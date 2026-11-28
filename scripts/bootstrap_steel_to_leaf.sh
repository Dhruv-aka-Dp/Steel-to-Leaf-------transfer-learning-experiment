#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV_PYTHON="$ROOT/.venv/bin/python"
if [[ ! -x "$VENV_PYTHON" ]]; then
  if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 is required to create the project environment." >&2
    exit 2
  fi
  python3 -m venv "$ROOT/.venv"
fi

echo "Installing pinned project dependencies..."
"$VENV_PYTHON" -m pip install --disable-pip-version-check \
  -r "$ROOT/requirements.txt"

mkdir -p \
  "$ROOT/data/raw" \
  "$ROOT/data/processed" \
  "$ROOT/experiments/checkpoints" \
  "$ROOT/experiments/logs" \
  "$ROOT/reports/metrics" \
  "$ROOT/reports/figures"

echo
echo "Checking Python, PyTorch, MPS, and configuration files..."
"$VENV_PYTHON" - <<'PY'
from pathlib import Path
import platform

import torch
import torchvision
import yaml

print(f"Python: {platform.python_version()}")
print(f"PyTorch: {torch.__version__}")
print(f"TorchVision: {torchvision.__version__}")
print(f"MPS available: {torch.backends.mps.is_available()}")

for config in sorted(Path("configs").rglob("*.yaml")):
    with config.open(encoding="utf-8") as handle:
        yaml.safe_load(handle)
    print(f"Valid YAML: {config}")
PY

echo
echo "Running project tests..."
"$VENV_PYTHON" -m pytest -q

echo
for manifest in \
  data/processed/neu_cls_manifest.csv \
  data/processed/plantvillage_manifest.csv; do
  if [[ -f "$manifest" ]]; then
    printf 'Dataset manifest available: %s\n' "$manifest"
  else
    printf 'Dataset manifest not present yet: %s\n' "$manifest"
  fi
done

printf '\nSetup verification complete. No dataset, checkpoint, or report was removed.\n'
