#!/usr/bin/env bash
# run_saturation.sh — GPU saturation sweep + plot generation
# Runs on GCP T4 instance. Requires CUDA MPS support (exclusive compute mode).
#
# Usage:
#   bash scripts/run_saturation.sh [extra args passed to run_saturation_sweep.py]
#
# Examples:
#   bash scripts/run_saturation.sh
#   bash scripts/run_saturation.sh --models resnet18 resnet50 --epochs 5

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$REPO_ROOT"

echo "=== Saturation sweep ==="
python scripts/run_saturation_sweep.py "$@"

echo ""
echo "=== Generating saturation plots ==="
python -m plots.saturation

echo ""
echo "Done. Plots written to plots/out/"
