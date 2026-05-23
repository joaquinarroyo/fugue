#!/usr/bin/env bash
# UnifiedNN executor: framework-level single-process / shared CUDA context.
# Compares against sequential baseline (T_seq) and MPS/Ray (parallel paths).
#
# Usage:
#   ./run_unifiednn.sh                  # run all (E01-E15), default features
#   ./run_unifiednn.sh 8:12             # run E08-E12 (inclusive)
#   ./run_unifiednn.sh 8:               # run E08-E15
#   ./run_unifiednn.sh 1,4,5,6          # run only E01, E04, E05, E06
#   ./run_unifiednn.sh 8: --compile     # run E08-E15 with torch.compile
#   ./run_unifiednn.sh --no-vmap        # force vectorized_fwd=False (streams)
#   ./run_unifiednn.sh --vmap           # force vectorized_fwd=True (vmap)

set -euo pipefail

# Parse args: optional selection spec + --compile / --vmap / --no-vmap flags
SELECTION=""
COMPILE=""
VMAP=""
for arg in "$@"; do
    if [[ "$arg" == "--compile" ]]; then
        COMPILE="--compile"
    elif [[ "$arg" == "--vmap" ]]; then
        VMAP="--enable-vectorized-fwd"
    elif [[ "$arg" == "--no-vmap" ]]; then
        VMAP="--no-enable-vectorized-fwd"
    elif [[ -z "$SELECTION" ]]; then
        SELECTION="$arg"
    fi
done

# Build SELECTED array from selection spec
# Formats: empty → all, "a:b" → range a..b, "a:" → range a..15, "a,b,c" → list
SELECTED=()
if [[ -z "$SELECTION" ]]; then
    for ((i=1; i<=15; i++)); do SELECTED+=($i); done
elif [[ "$SELECTION" == *","* ]]; then
    IFS=',' read -ra SELECTED <<< "$SELECTION"
elif [[ "$SELECTION" == *":"* ]]; then
    _a="${SELECTION%%:*}"
    _b="${SELECTION##*:}"
    [[ -z "$_b" ]] && _b=15
    for ((i=_a; i<=_b; i++)); do SELECTED+=($i); done
else
    SELECTED=("$SELECTION")
fi

should_run() {
    local n; for n in "${SELECTED[@]}"; do [[ "$n" -eq "$1" ]] && return 0; done; return 1
}

SEL_DISPLAY=$(IFS=','; echo "${SELECTED[*]}")
VMAP_DISPLAY="${VMAP:-default}"
echo "======================================================================"
echo "UNIFIEDNN: Single-process Execution  ([${SEL_DISPLAY}])  compile=${COMPILE:-off}  vmap=${VMAP_DISPLAY}"
echo "======================================================================"

SEED=42
GPU=0

# ─── Ensemble (E01-E06) ───

# E01: CIFAR-10 + ResNet18 (ENS N=3)
if should_run 1; then
    echo -e "\n[1/15] E01: CIFAR-10 + ResNet18 (ENS N=3)"
    python -m experiments.cli --exp E01 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# E02: CIFAR-10 + ResNet18 (ENS N=7)
if should_run 2; then
    echo -e "\n[2/15] E02: CIFAR-10 + ResNet18 (ENS N=7)"
    python -m experiments.cli --exp E02 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# E03: CIFAR-100 + ResNet50 (ENS N=2)
if should_run 3; then
    echo -e "\n[3/15] E03: CIFAR-100 + ResNet50 (ENS N=2)"
    python -m experiments.cli --exp E03 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# E04: CIFAR-100 + ResNet50 (ENS N=5)
if should_run 4; then
    echo -e "\n[4/15] E04: CIFAR-100 + ResNet50 (ENS N=5)"
    python -m experiments.cli --exp E04 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# E05: CalHousing + MLP (ENS N=5, regression)
if should_run 5; then
    echo -e "\n[5/15] E05: CalHousing + MLP (ENS N=5)"
    python -m experiments.cli --exp E05 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# E06: CalHousing + MLP (ENS N=15, regression)
if should_run 6; then
    echo -e "\n[6/15] E06: CalHousing + MLP (ENS N=15)"
    python -m experiments.cli --exp E06 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# ─── Cross-Validation (E07-E11) ───

# E07: CIFAR-10 + MobileNetV3 (CV 3-fold)
if should_run 7; then
    echo -e "\n[7/15] E07: CIFAR-10 + MobileNetV3 (CV 3-fold)"
    python -m experiments.cli --exp E07 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# E08: CIFAR-100 + ResNet18 (CV 3-fold)
if should_run 8; then
    echo -e "\n[8/15] E08: CIFAR-100 + ResNet18 (CV 3-fold)"
    python -m experiments.cli --exp E08 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# E09: CIFAR-100 + MobileNetV3 (CV 5-fold)
if should_run 9; then
    echo -e "\n[9/15] E09: CIFAR-100 + MobileNetV3 (CV 5-fold)"
    python -m experiments.cli --exp E09 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# E10: CIFAR-10 + ResNet18 (CV 5-fold)
if should_run 10; then
    echo -e "\n[10/15] E10: CIFAR-10 + ResNet18 (CV 5-fold)"
    python -m experiments.cli --exp E10 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# E11: CIFAR-100 + ResNet50 (CV 5-fold)
if should_run 11; then
    echo -e "\n[11/15] E11: CIFAR-100 + ResNet50 (CV 5-fold)"
    python -m experiments.cli --exp E11 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# ─── HPO (E12-E15) ───

# E12: CIFAR-10 + ResNet18 (HPO 6 trials)
if should_run 12; then
    echo -e "\n[12/15] E12: CIFAR-10 + ResNet18 (HPO 6 trials)"
    python -m experiments.cli --exp E12 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# E13: CIFAR-10 + ResNet50 (HPO 6 trials)
if should_run 13; then
    echo -e "\n[13/15] E13: CIFAR-10 + ResNet50 (HPO 6 trials)"
    python -m experiments.cli --exp E13 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# E14: CIFAR-10 + SimpleCNN (HPO 8 trials)
if should_run 14; then
    echo -e "\n[14/15] E14: CIFAR-10 + SimpleCNN (HPO 8 trials)"
    python -m experiments.cli --exp E14 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# E15: CIFAR-100 + MobileNetV3 (HPO 9 trials)
if should_run 15; then
    echo -e "\n[15/15] E15: CIFAR-100 + MobileNetV3 (HPO 9 trials)"
    python -m experiments.cli --exp E15 --exec unifiednn --seed $SEED $COMPILE $VMAP
fi

# E16/E17 are L4-only ablation experiments — see scripts/run_ablation.sh

echo -e "\n======================================================================"
echo "UnifiedNN complete. Results in runs/master_groups.csv"
echo "======================================================================"
