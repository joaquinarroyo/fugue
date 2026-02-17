#!/usr/bin/env bash

# Sanity check experiment: MNIST + SimpleCNN
# Verifies that all executors (seq, mp, ray) can run the simplest experiment

set -euo pipefail

echo "======================================================================"
echo "SANITY CHECK: MNIST + SimpleCNN"
echo "======================================================================"

SEED=42
NUM_WORKERS=2  # For sanity check, we can use a small number of workers

echo -e "\n[1/3] E01: MNIST + SimpleCNN in SEQUENTIAL mode"
python -m experiments.cli --exp E01 --exec seq --seed $SEED --no-save-results

echo -e "\n[2/3] E01: MNIST + SimpleCNN in MPS mode"
python -m experiments.cli --exp E01 --exec mp --seed $SEED --num-workers $NUM_WORKERS --no-save-results

echo -e "\n[3/3] E01: MNIST + SimpleCNN in RAY mode"
python -m experiments.cli --exp E01 --exec ray --seed $SEED --num-workers $NUM_WORKERS --no-save-results
