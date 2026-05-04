#!/usr/bin/env bash
# Ray executor wrapper
# Usage:
#   ./run_ray.sh                                      # run all (E01-E16), scheduler=fifo
#   ./run_ray.sh 8:                                   # run E08-E16
#   ./run_ray.sh 8:12                                 # run E08-E12 (inclusive)
#   ./run_ray.sh 1,4,5,6                              # run only E01, E04, E05, E06
#   ./run_ray.sh 8: --compile                         # run E08-E16 with torch.compile
#   ./run_ray.sh 12 --scheduler fifo                  # HPO with fifo scheduler
#   ./run_ray.sh 1,4,5,6 --compile --scheduler median # combined

set -euo pipefail

# Ray does NOT use MPS. If a previous run left the GPU in EXCLUSIVE_PROCESS
# mode, multiple Ray workers can't acquire CUDA simultaneously. Reset to DEFAULT.
export PATH="/usr/sbin:$PATH"
echo "[INFO] Resetting GPU compute mode to DEFAULT for Ray..."
sudo nvidia-smi -i 0 -c DEFAULT 2>/dev/null || \
    echo "[WARN] Could not reset compute mode (may need sudo). Continuing..."

# Parse args: optional selection spec + optional --compile/--scheduler anywhere
SELECTION=""
COMPILE=""
SCHEDULER="fifo"
SKIP_NEXT=0
for arg in "$@"; do
    if [[ $SKIP_NEXT -eq 1 ]]; then
        SCHEDULER="$arg"
        SKIP_NEXT=0
    elif [[ "$arg" == "--compile" ]]; then
        COMPILE="--compile"
    elif [[ "$arg" == "--scheduler" ]]; then
        SKIP_NEXT=1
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
echo "RAY: Ray executor wrapper  ([${SEL_DISPLAY}])  scheduler=$SCHEDULER  compile=${COMPILE:-off}"
echo "======================================================================"

SEED=42

# ─── Ensemble (E01-E06) ───

if should_run 1; then
    echo -e "\n[1/16] E01: CIFAR-10 + ResNet18 (ENS N=3)"
    python -m experiments.cli --exp E01 --exec ray --seed $SEED $COMPILE
fi

if should_run 2; then
    echo -e "\n[2/16] E02: CIFAR-10 + ResNet18 (ENS N=7)"
    python -m experiments.cli --exp E02 --exec ray --seed $SEED $COMPILE
fi

if should_run 3; then
    echo -e "\n[3/16] E03: CIFAR-100 + ResNet50 (ENS N=2)"
    python -m experiments.cli --exp E03 --exec ray --seed $SEED $COMPILE
fi

if should_run 4; then
    echo -e "\n[4/16] E04: CIFAR-100 + ResNet50 (ENS N=5)"
    python -m experiments.cli --exp E04 --exec ray --seed $SEED $COMPILE
fi

if should_run 5; then
    echo -e "\n[5/16] E05: CalHousing + MLP (ENS N=5)"
    python -m experiments.cli --exp E05 --exec ray --seed $SEED $COMPILE
fi

if should_run 6; then
    echo -e "\n[6/16] E06: CalHousing + MLP (ENS N=15)"
    python -m experiments.cli --exp E06 --exec ray --seed $SEED $COMPILE
fi

# ─── Cross-Validation (E07-E11) ───

if should_run 7; then
    echo -e "\n[7/16] E07: CIFAR-10 + MobileNetV3 (CV 3-fold)"
    python -m experiments.cli --exp E07 --exec ray --seed $SEED $COMPILE
fi

if should_run 8; then
    echo -e "\n[8/16] E08: CIFAR-100 + ResNet18 (CV 3-fold)"
    python -m experiments.cli --exp E08 --exec ray --seed $SEED $COMPILE
fi

if should_run 9; then
    echo -e "\n[9/16] E09: CIFAR-100 + MobileNetV3 (CV 5-fold)"
    python -m experiments.cli --exp E09 --exec ray --seed $SEED $COMPILE
fi

if should_run 10; then
    echo -e "\n[10/16] E10: CIFAR-10 + ResNet18 (CV 5-fold)"
    python -m experiments.cli --exp E10 --exec ray --seed $SEED $COMPILE
fi

if should_run 11; then
    echo -e "\n[11/16] E11: CIFAR-100 + ResNet50 (CV 5-fold)"
    python -m experiments.cli --exp E11 --exec ray --seed $SEED $COMPILE
fi

# ─── HPO (E12-E15) ───

if should_run 12; then
    echo -e "\n[12/16] E12: CIFAR-10 + ResNet18 (HPO 6 trials)"
    python -m experiments.cli --exp E12 --exec ray --scheduler $SCHEDULER --seed $SEED $COMPILE
fi

if should_run 13; then
    echo -e "\n[13/16] E13: CIFAR-10 + ResNet50 (HPO 6 trials)"
    python -m experiments.cli --exp E13 --exec ray --scheduler $SCHEDULER --seed $SEED $COMPILE
fi

if should_run 14; then
    echo -e "\n[14/16] E14: CIFAR-10 + SimpleCNN (HPO 8 trials)"
    python -m experiments.cli --exp E14 --exec ray --scheduler $SCHEDULER --seed $SEED $COMPILE
fi

if should_run 15; then
    echo -e "\n[15/16] E15: CIFAR-100 + MobileNetV3 (HPO 9 trials)"
    python -m experiments.cli --exp E15 --exec ray --scheduler $SCHEDULER --seed $SEED $COMPILE
fi

# ─── Multi-Model heterogéneo (E16, replica del paper UnifiedNN) ───

if should_run 16; then
    echo -e "\n[16/16] E16: LeNet/MNIST + ResNet18/CIFAR-10 + ResNet50/CIFAR-100 (multi-model)"
    python -m experiments.cli --exp E16 --exec ray --seed $SEED $COMPILE
fi

echo -e "\n======================================================================"
echo "Ray runs complete. Results in runs/master_groups.csv"
echo "======================================================================"
