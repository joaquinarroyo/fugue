#!/usr/bin/env bash
# Ray executor wrapper
# Usage:
#   ./run_ray.sh              # run all (E01-E12)
#   ./run_ray.sh 8            # run E08-E12
#   ./run_ray.sh 8 12 random  # run E08-E12 using random search

set -euo pipefail

START=${1:-1}
END=${2:-12}
SEARCH_TYPE=${3:-grid}

should_run() { [[ $1 -ge $START && $1 -le $END ]]; }

echo "======================================================================"
echo "RAY: Ray executor wrapper  (E$(printf '%02d' $START)..E$(printf '%02d' $END))"
echo "======================================================================"

SEED=42
GPU=0
K=3
NUM_WORKERS=2

if should_run 1; then
    echo -e "\n[1/12] E01: MNIST + SimpleCNN"
    python -m experiments.cli --exp E01 --exec ray --k $K --seed $SEED --gpu $GPU
fi

if should_run 2; then
    echo -e "\n[2/12] E02: CIFAR-10 + MobileNetV3 (CV)"
    python -m experiments.cli --exp E02 --exec ray --k $K --seed $SEED --gpu $GPU
fi

if should_run 3; then
    echo -e "\n[3/12] E03: CIFAR-10 + ResNet18"
    python -m experiments.cli --exp E03 --exec ray --k $K --seed $SEED --gpu $GPU
fi

if should_run 4; then
    echo -e "\n[4/12] E04: CIFAR-100 + ResNet18 (CV)"
    python -m experiments.cli --exp E04 --exec ray --k $K --seed $SEED --gpu $GPU
fi

if should_run 5; then
    echo -e "\n[5/12] E05: CIFAR-10 + ResNet18 (HPO)"
    python -m experiments.cli --exp E05 --exec ray --search-type $SEARCH_TYPE --seed $SEED --gpu $GPU --num-workers $NUM_WORKERS
fi

if should_run 6; then
    echo -e "\n[6/12] E06: CIFAR-10 + ResNet50 (HPO)"
    python -m experiments.cli --exp E06 --exec ray --search-type $SEARCH_TYPE --seed $SEED --gpu $GPU --num-workers $NUM_WORKERS
fi

if should_run 7; then
    echo -e "\n[7/12] E07: Flowers102 + ResNet50"
    python -m experiments.cli --exp E07 --exec ray --k $K --seed $SEED --gpu $GPU --num-workers $NUM_WORKERS
fi

if should_run 8; then
    echo -e "\n[8/12] E08: CIFAR-100 + MobileNetV3 (CV 5-fold)"
    python -m experiments.cli --exp E08 --exec ray --k 5 --seed $SEED --gpu $GPU --num-workers $NUM_WORKERS
fi

if should_run 9; then
    echo -e "\n[9/12] E09: CIFAR-10 + SimpleCNN (HPO 6-trial)"
    python -m experiments.cli --exp E09 --exec ray --search-type $SEARCH_TYPE --seed $SEED --gpu $GPU --num-workers $NUM_WORKERS
fi

if should_run 10; then
    echo -e "\n[10/12] E10: CIFAR-10 + ResNet18 (CV 5-fold)"
    python -m experiments.cli --exp E10 --exec ray --k 5 --seed $SEED --gpu $GPU --num-workers $NUM_WORKERS
fi

if should_run 11; then
    echo -e "\n[11/12] E11: CIFAR-100 + MobileNetV3 (HPO 4-trial)"
    python -m experiments.cli --exp E11 --exec ray --search-type $SEARCH_TYPE --seed $SEED --gpu $GPU --num-workers $NUM_WORKERS
fi

if should_run 12; then
    echo -e "\n[12/12] E12: CIFAR-100 + ResNet50 (CV 5-fold)"
    python -m experiments.cli --exp E12 --exec ray --k 5 --seed $SEED --gpu $GPU --num-workers $NUM_WORKERS
fi

echo -e "\n======================================================================"
echo "Ray runs complete. Results in runs/master_groups.csv"
echo "======================================================================"
