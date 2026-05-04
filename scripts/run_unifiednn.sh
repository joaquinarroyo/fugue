#!/usr/bin/env bash
# UnifiedNN executor: framework-level single-process / shared CUDA context.
# Compares against sequential baseline (T_seq) and MPS/Ray (parallel paths).
#
# Usage:
#   ./run_unifiednn.sh                  # run all (E01-E16)
#   ./run_unifiednn.sh 8:12             # run E08-E12 (inclusive)
#   ./run_unifiednn.sh 8:               # run E08-E16
#   ./run_unifiednn.sh 1,4,5,6          # run only E01, E04, E05, E06
#   ./run_unifiednn.sh 8: --compile     # run E08-E16 with torch.compile

set -euo pipefail

# Parse args: optional selection spec + optional --compile anywhere
SELECTION=""
COMPILE=""
for arg in "$@"; do
    if [[ "$arg" == "--compile" ]]; then
        COMPILE="--compile"
    elif [[ -z "$SELECTION" ]]; then
        SELECTION="$arg"
    fi
done

# Build SELECTED array from selection spec
# Formats: empty → all, "a:b" → range a..b, "a:" → range a..16, "a,b,c" → list
SELECTED=()
if [[ -z "$SELECTION" ]]; then
    for ((i=1; i<=16; i++)); do SELECTED+=($i); done
elif [[ "$SELECTION" == *","* ]]; then
    IFS=',' read -ra SELECTED <<< "$SELECTION"
elif [[ "$SELECTION" == *":"* ]]; then
    _a="${SELECTION%%:*}"
    _b="${SELECTION##*:}"
    [[ -z "$_b" ]] && _b=16
    for ((i=_a; i<=_b; i++)); do SELECTED+=($i); done
else
    SELECTED=("$SELECTION")
fi

should_run() {
    local n; for n in "${SELECTED[@]}"; do [[ "$n" -eq "$1" ]] && return 0; done; return 1
}

SEL_DISPLAY=$(IFS=','; echo "${SELECTED[*]}")
echo "======================================================================"
echo "UNIFIEDNN: Single-process Execution  ([${SEL_DISPLAY}])  compile=${COMPILE:-off}"
echo "======================================================================"

SEED=42
GPU=0

# ─── Ensemble (E01-E06) ───

# E01: CIFAR-10 + ResNet18 (ENS N=3)
if should_run 1; then
    echo -e "\n[1/16] E01: CIFAR-10 + ResNet18 (ENS N=3)"
    python -m experiments.cli --exp E01 --exec unifiednn --seed $SEED $COMPILE
fi

# E02: CIFAR-10 + ResNet18 (ENS N=7)
if should_run 2; then
    echo -e "\n[2/16] E02: CIFAR-10 + ResNet18 (ENS N=7)"
    python -m experiments.cli --exp E02 --exec unifiednn --seed $SEED $COMPILE
fi

# E03: CIFAR-100 + ResNet50 (ENS N=2)
if should_run 3; then
    echo -e "\n[3/16] E03: CIFAR-100 + ResNet50 (ENS N=2)"
    python -m experiments.cli --exp E03 --exec unifiednn --seed $SEED $COMPILE
fi

# E04: CIFAR-100 + ResNet50 (ENS N=5)
if should_run 4; then
    echo -e "\n[4/16] E04: CIFAR-100 + ResNet50 (ENS N=5)"
    python -m experiments.cli --exp E04 --exec unifiednn --seed $SEED $COMPILE
fi

# E05: CalHousing + MLP (ENS N=5, regression)
if should_run 5; then
    echo -e "\n[5/16] E05: CalHousing + MLP (ENS N=5)"
    python -m experiments.cli --exp E05 --exec unifiednn --seed $SEED $COMPILE
fi

# E06: CalHousing + MLP (ENS N=15, regression)
if should_run 6; then
    echo -e "\n[6/16] E06: CalHousing + MLP (ENS N=15)"
    python -m experiments.cli --exp E06 --exec unifiednn --seed $SEED $COMPILE
fi

# ─── Cross-Validation (E07-E11) ───

# E07: CIFAR-10 + MobileNetV3 (CV 3-fold)
if should_run 7; then
    echo -e "\n[7/16] E07: CIFAR-10 + MobileNetV3 (CV 3-fold)"
    python -m experiments.cli --exp E07 --exec unifiednn --seed $SEED $COMPILE
fi

# E08: CIFAR-100 + ResNet18 (CV 3-fold)
if should_run 8; then
    echo -e "\n[8/16] E08: CIFAR-100 + ResNet18 (CV 3-fold)"
    python -m experiments.cli --exp E08 --exec unifiednn --seed $SEED $COMPILE
fi

# E09: CIFAR-100 + MobileNetV3 (CV 5-fold)
if should_run 9; then
    echo -e "\n[9/16] E09: CIFAR-100 + MobileNetV3 (CV 5-fold)"
    python -m experiments.cli --exp E09 --exec unifiednn --seed $SEED $COMPILE
fi

# E10: CIFAR-10 + ResNet18 (CV 5-fold)
if should_run 10; then
    echo -e "\n[10/16] E10: CIFAR-10 + ResNet18 (CV 5-fold)"
    python -m experiments.cli --exp E10 --exec unifiednn --seed $SEED $COMPILE
fi

# E11: CIFAR-100 + ResNet50 (CV 5-fold)
if should_run 11; then
    echo -e "\n[11/16] E11: CIFAR-100 + ResNet50 (CV 5-fold)"
    python -m experiments.cli --exp E11 --exec unifiednn --seed $SEED $COMPILE
fi

# ─── HPO (E12-E15) ───

# E12: CIFAR-10 + ResNet18 (HPO 6 trials)
if should_run 12; then
    echo -e "\n[12/16] E12: CIFAR-10 + ResNet18 (HPO 6 trials)"
    python -m experiments.cli --exp E12 --exec unifiednn --seed $SEED $COMPILE
fi

# E13: CIFAR-10 + ResNet50 (HPO 6 trials)
if should_run 13; then
    echo -e "\n[13/16] E13: CIFAR-10 + ResNet50 (HPO 6 trials)"
    python -m experiments.cli --exp E13 --exec unifiednn --seed $SEED $COMPILE
fi

# E14: CIFAR-10 + SimpleCNN (HPO 8 trials)
if should_run 14; then
    echo -e "\n[14/16] E14: CIFAR-10 + SimpleCNN (HPO 8 trials)"
    python -m experiments.cli --exp E14 --exec unifiednn --seed $SEED $COMPILE
fi

# E15: CIFAR-100 + MobileNetV3 (HPO 9 trials)
if should_run 15; then
    echo -e "\n[15/16] E15: CIFAR-100 + MobileNetV3 (HPO 9 trials)"
    python -m experiments.cli --exp E15 --exec unifiednn --seed $SEED $COMPILE
fi

# ─── Multi-Model heterogéneo (E16, replica del paper UnifiedNN) ───

# E16: LeNet/MNIST + ResNet18/CIFAR-10 + ResNet50/CIFAR-100
if should_run 16; then
    echo -e "\n[16/16] E16: LeNet/MNIST + ResNet18/CIFAR-10 + ResNet50/CIFAR-100 (multi-model)"
    python -m experiments.cli --exp E16 --exec unifiednn --seed $SEED $COMPILE
fi

echo -e "\n======================================================================"
echo "UnifiedNN complete. Results in runs/master_groups.csv"
echo "======================================================================"
