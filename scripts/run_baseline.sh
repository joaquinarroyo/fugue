#!/usr/bin/env bash
# Sequential baseline experiments
# Establishes T_seq for speedup calculation

set -euo pipefail

echo "======================================================================"
echo "BASELINE: Sequential Execution"
echo "======================================================================"

SEED=42
GPU=0
K=3  # repeats/folds

# E01: MNIST + SimpleCNN (sanity check)
echo -e "\n[1/7] E01: MNIST + SimpleCNN"
python -m experiments.cli --exp E01 --exec seq --k $K --seed $SEED --gpu $GPU

# E02: CIFAR-10 + MobileNetV3 (CV lightweight)
echo -e "\n[2/7] E02: CIFAR-10 + MobileNetV3 (CV)"
python -m experiments.cli --exp E02 --exec seq --k $K --seed $SEED --gpu $GPU

# E03: CIFAR-10 + ResNet18 (baseline)
echo -e "\n[3/7] E03: CIFAR-10 + ResNet18"
python -m experiments.cli --exp E03 --exec seq --k $K --seed $SEED --gpu $GPU

# E04: CIFAR-100 + ResNet18 (CV realistic)
echo -e "\n[4/7] E04: CIFAR-100 + ResNet18 (CV)"
python -m experiments.cli --exp E04 --exec seq --k $K --seed $SEED --gpu $GPU

# E05: CIFAR-10 + ResNet18 (HPO)
echo -e "\n[5/7] E05: CIFAR-10 + ResNet18 (HPO)"
python -m experiments.cli --exp E05 --exec seq --trials "lr=1e-3;lr=3e-4;lr=1e-4" --seed $SEED --gpu $GPU

# E06: CIFAR-10 + ResNet50 (HPO heavy)
echo -e "\n[6/7] E06: CIFAR-10 + ResNet50 (HPO)"
python -m experiments.cli --exp E06 --exec seq --trials "lr=1e-3;lr=3e-4;lr=1e-4" --seed $SEED --gpu $GPU

# E07: Flowers102 + ResNet50 (compute-bound)
echo -e "\n[7/7] E07: Flowers102 + ResNet50"
python -m experiments.cli --exp E07 --exec seq --k $K --seed $SEED --gpu $GPU

echo -e "\n======================================================================"
echo "Baseline complete. Results in runs/master_groups.csv"
echo "======================================================================"
