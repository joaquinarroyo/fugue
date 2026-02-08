#!/usr/bin/env bash
# Sequential baseline experiments
# Establishes T_seq for speedup calculation
#
# Usage:
#   ./run_baseline.sh              # run all (E01-E12)
#   ./run_baseline.sh 8            # run E08-E12
#   ./run_baseline.sh 8 10         # run E08-E10

set -euo pipefail

START=${1:-1}
END=${2:-12}

should_run() { [[ $1 -ge $START && $1 -le $END ]]; }

echo "======================================================================"
echo "BASELINE: Sequential Execution  (E$(printf '%02d' $START)..E$(printf '%02d' $END))"
echo "======================================================================"

SEED=42
GPU=0
K=3  # repeats/folds

# E01: MNIST + SimpleCNN (sanity check)
if should_run 1; then
echo -e "\n[1/12] E01: MNIST + SimpleCNN"
python -m experiments.cli --exp E01 --exec seq --k $K --seed $SEED --gpu $GPU
fi

# E02: CIFAR-10 + MobileNetV3 (CV lightweight)
if should_run 2; then
echo -e "\n[2/12] E02: CIFAR-10 + MobileNetV3 (CV)"
python -m experiments.cli --exp E02 --exec seq --k $K --seed $SEED --gpu $GPU
fi

# E03: CIFAR-10 + ResNet18 (baseline)
if should_run 3; then
echo -e "\n[3/12] E03: CIFAR-10 + ResNet18"
python -m experiments.cli --exp E03 --exec seq --k $K --seed $SEED --gpu $GPU
fi

# E04: CIFAR-100 + ResNet18 (CV realistic)
if should_run 4; then
echo -e "\n[4/12] E04: CIFAR-100 + ResNet18 (CV)"
python -m experiments.cli --exp E04 --exec seq --k $K --seed $SEED --gpu $GPU
fi

# E05: CIFAR-10 + ResNet18 (HPO)
if should_run 5; then
echo -e "\n[5/12] E05: CIFAR-10 + ResNet18 (HPO)"
python -m experiments.cli --exp E05 --exec seq --trials "lr=1e-3;lr=3e-4;lr=1e-4" --seed $SEED --gpu $GPU
fi

# E06: CIFAR-10 + ResNet50 (HPO heavy)
if should_run 6; then
echo -e "\n[6/12] E06: CIFAR-10 + ResNet50 (HPO)"
python -m experiments.cli --exp E06 --exec seq --trials "lr=1e-3;lr=3e-4;lr=1e-4" --seed $SEED --gpu $GPU
fi

# E07: Flowers102 + ResNet50 (compute-bound)
if should_run 7; then
echo -e "\n[7/12] E07: Flowers102 + ResNet50"
python -m experiments.cli --exp E07 --exec seq --k $K --seed $SEED --gpu $GPU
fi

# E08: CIFAR-100 + MobileNetV3 (CV 5-fold, bs=64, ep=8)
if should_run 8; then
echo -e "\n[8/12] E08: CIFAR-100 + MobileNetV3 (CV 5-fold)"
python -m experiments.cli --exp E08 --exec seq --k 5 --seed $SEED --gpu $GPU
fi

# E09: CIFAR-10 + SimpleCNN (HPO 6-trial, bs=32, ep=10)
if should_run 9; then
echo -e "\n[9/12] E09: CIFAR-10 + SimpleCNN (HPO 6-trial)"
python -m experiments.cli --exp E09 --exec seq --trials "lr=1e-3;lr=5e-4;lr=3e-4;lr=1e-4;lr=5e-5;lr=3e-5" --seed $SEED --gpu $GPU
fi

# E10: CIFAR-10 + ResNet18 (CV 5-fold, bs=32, ep=8)
if should_run 10; then
echo -e "\n[10/12] E10: CIFAR-10 + ResNet18 (CV 5-fold)"
python -m experiments.cli --exp E10 --exec seq --k 5 --seed $SEED --gpu $GPU
fi

# E11: CIFAR-100 + MobileNetV3 (HPO 4-trial, bs=32, ep=10)
if should_run 11; then
echo -e "\n[11/12] E11: CIFAR-100 + MobileNetV3 (HPO 4-trial)"
python -m experiments.cli --exp E11 --exec seq --trials "lr=1e-3;lr=3e-4;lr=1e-4;lr=5e-5" --seed $SEED --gpu $GPU
fi

# E12: CIFAR-100 + ResNet50 (CV 5-fold, bs=16, ep=5)
if should_run 12; then
echo -e "\n[12/12] E12: CIFAR-100 + ResNet50 (CV 5-fold)"
python -m experiments.cli --exp E12 --exec seq --k 5 --seed $SEED --gpu $GPU
fi

echo -e "\n======================================================================"
echo "Baseline complete. Results in runs/master_groups.csv"
echo "======================================================================"
