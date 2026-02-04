#!/usr/bin/env bash
# Parallel execution experiments (with optional MPS)
# Compares against sequential baseline

set -euo pipefail

# Disable nested DataLoader workers in parallel mode
export DATALOADER_NUM_WORKERS=0

# MPS flag (pass --mps to enable)
USE_MPS=""
if [[ "${1:-}" == "--mps" ]]; then
    USE_MPS="--use-mps"
    echo "[INFO] Running WITH MPS"
else
    echo "[INFO] Running WITHOUT MPS"
fi

echo "======================================================================"
echo "PARALLEL: Multiprocess Execution"
echo "======================================================================"

SEED=42
GPU=0
K=3

# E01: MNIST + SimpleCNN
echo -e "\n[1/7] E01: MNIST + SimpleCNN"
python -m experiments.cli --exp E01 --exec mp --k $K --seed $SEED --gpu $GPU $USE_MPS

# E02: CIFAR-10 + MobileNetV3 (CV)
echo -e "\n[2/7] E02: CIFAR-10 + MobileNetV3 (CV)"
python -m experiments.cli --exp E02 --exec mp --k $K --seed $SEED --gpu $GPU $USE_MPS

# E03: CIFAR-10 + ResNet18
echo -e "\n[3/7] E03: CIFAR-10 + ResNet18"
python -m experiments.cli --exp E03 --exec mp --k $K --seed $SEED --gpu $GPU $USE_MPS

# E04: CIFAR-100 + ResNet18 (CV)
echo -e "\n[4/7] E04: CIFAR-100 + ResNet18 (CV)"
python -m experiments.cli --exp E04 --exec mp --k $K --seed $SEED --gpu $GPU $USE_MPS

# E05: CIFAR-10 + ResNet18 (HPO)
echo -e "\n[5/7] E05: CIFAR-10 + ResNet18 (HPO)"
python -m experiments.cli --exp E05 --exec mp --trials "lr=1e-3;lr=3e-4;lr=1e-4" --seed $SEED --gpu $GPU $USE_MPS

# E06: CIFAR-10 + ResNet50 (HPO)
echo -e "\n[6/7] E06: CIFAR-10 + ResNet50 (HPO)"
python -m experiments.cli --exp E06 --exec mp --trials "lr=1e-3;lr=3e-4;lr=1e-4" --seed $SEED --gpu $GPU $USE_MPS

# E07: Flowers102 + ResNet50
echo -e "\n[7/7] E07: Flowers102 + ResNet50"
python -m experiments.cli --exp E07 --exec mp --k $K --seed $SEED --gpu $GPU $USE_MPS

echo -e "\n======================================================================"
echo "Parallel complete. Results in runs/master_groups.csv"
echo "Run: python scripts/plot_results.py"
echo "======================================================================"
