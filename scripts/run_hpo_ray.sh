#!/usr/bin/env bash
# HPO experiments with Ray — rotate over multiple schedulers
#
# Usage:
#   ./run_hpo_ray.sh                                        # E12-E15, schedulers=fifo,asha
#   ./run_hpo_ray.sh 12,14                                  # only E12 and E14
#   ./run_hpo_ray.sh 12:14                                  # E12-E14 (inclusive)
#   ./run_hpo_ray.sh 13:                                    # E13-E15
#   ./run_hpo_ray.sh --schedulers fifo                      # all HPO, fifo only
#   ./run_hpo_ray.sh --schedulers fifo,asha,median          # all HPO, three schedulers
#   ./run_hpo_ray.sh 12,13 --schedulers asha                # E12+E13, asha only
#   ./run_hpo_ray.sh 14 --schedulers fifo,asha --compile    # E14, both schedulers, compiled

set -euo pipefail

export PATH="/usr/sbin:$PATH"
echo "[INFO] Resetting GPU compute mode to DEFAULT for Ray..."
sudo nvidia-smi -i 0 -c DEFAULT 2>/dev/null || \
    echo "[WARN] Could not reset compute mode (may need sudo). Continuing..."

# ── Parse args ───────────────────────────────────────────────────────────────
SELECTION=""
SCHEDULERS="fifo,asha"
COMPILE=""
SKIP_NEXT=0
SKIP_KIND=""

for arg in "$@"; do
    if [[ $SKIP_NEXT -eq 1 ]]; then
        case "$SKIP_KIND" in
            schedulers) SCHEDULERS="$arg" ;;
        esac
        SKIP_NEXT=0
        SKIP_KIND=""
    elif [[ "$arg" == "--schedulers" ]]; then
        SKIP_NEXT=1
        SKIP_KIND="schedulers"
    elif [[ "$arg" == "--compile" ]]; then
        COMPILE="--compile"
    elif [[ -z "$SELECTION" ]]; then
        SELECTION="$arg"
    fi
done

# ── Build SELECTED (HPO experiments: 12–15) ──────────────────────────────────
HPO_MIN=12
HPO_MAX=15
SELECTED=()
if [[ -z "$SELECTION" ]]; then
    for ((i=HPO_MIN; i<=HPO_MAX; i++)); do SELECTED+=($i); done
elif [[ "$SELECTION" == *","* ]]; then
    IFS=',' read -ra SELECTED <<< "$SELECTION"
elif [[ "$SELECTION" == *":"* ]]; then
    _a="${SELECTION%%:*}"
    _b="${SELECTION##*:}"
    [[ -z "$_b" ]] && _b=$HPO_MAX
    for ((i=_a; i<=_b; i++)); do SELECTED+=($i); done
else
    SELECTED=("$SELECTION")
fi

# ── Build SCHED_LIST ─────────────────────────────────────────────────────────
IFS=',' read -ra SCHED_LIST <<< "$SCHEDULERS"

should_run() {
    local n; for n in "${SELECTED[@]}"; do [[ "$n" -eq "$1" ]] && return 0; done; return 1
}

SEL_DISPLAY=$(IFS=','; echo "${SELECTED[*]}")
SCHED_DISPLAY=$(IFS=','; echo "${SCHED_LIST[*]}")
echo "======================================================================"
echo "HPO RAY: experiments=[${SEL_DISPLAY}]  schedulers=[${SCHED_DISPLAY}]  compile=${COMPILE:-off}"
echo "======================================================================"

SEED=42

# ── Run: outer loop = schedulers, inner loop = experiments ───────────────────
for SCHEDULER in "${SCHED_LIST[@]}"; do
    echo -e "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "SCHEDULER: ${SCHEDULER}"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    if should_run 12; then
        echo -e "\nE12: CIFAR-10 + ResNet18 (HPO 6 trials)"
        python -m experiments.cli --exp E12 --exec ray --scheduler "$SCHEDULER" --seed $SEED $COMPILE
    fi

    if should_run 13; then
        echo -e "\nE13: CIFAR-10 + ResNet50 (HPO 6 trials)"
        python -m experiments.cli --exp E13 --exec ray --scheduler "$SCHEDULER" --seed $SEED $COMPILE
    fi

    if should_run 14; then
        echo -e "\nE14: CIFAR-10 + SimpleCNN (HPO 8 trials)"
        python -m experiments.cli --exp E14 --exec ray --scheduler "$SCHEDULER" --seed $SEED $COMPILE
    fi

    if should_run 15; then
        echo -e "\nE15: CIFAR-100 + MobileNetV3 (HPO 9 trials)"
        python -m experiments.cli --exp E15 --exec ray --scheduler "$SCHEDULER" --seed $SEED $COMPILE
    fi
done

echo -e "\n======================================================================"
echo "HPO Ray runs complete. Results in runs/master_groups.csv"
echo "======================================================================"
