#!/usr/bin/env bash
# E16: heterogeneous multi-model workload (replica del paper UnifiedNN, Group A).
# Runs LeNet/MNIST + ResNet18/CIFAR-10 + ResNet50/CIFAR-100 concurrently across
# the 4 executors (seq, mp, ray, unifiednn) for direct comparison.
#
# Usage:
#   ./run_e16.sh                           # all 4 executors, no compile
#   ./run_e16.sh --compile                 # all 4 executors with torch.compile
#   ./run_e16.sh seq,unifiednn             # only seq and unifiednn
#   ./run_e16.sh ray --compile             # only ray with torch.compile

set -euo pipefail

# Ensure nvidia-cuda-mps-server (in /usr/sbin) is reachable for the mp leg
export PATH="/usr/sbin:$PATH"

SEED=42
GPU=0
EXP=E16

# Parse args: optional executor list + optional --compile anywhere
EXECS=""
COMPILE=""
for arg in "$@"; do
    if [[ "$arg" == "--compile" ]]; then
        COMPILE="--compile"
    elif [[ -z "$EXECS" ]]; then
        EXECS="$arg"
    fi
done

# Default to all 4 executors
if [[ -z "$EXECS" ]]; then
    EXECS="seq,mp,ray,unifiednn"
fi

IFS=',' read -ra EXEC_LIST <<< "$EXECS"

should_run() {
    local needle="$1"
    local e
    for e in "${EXEC_LIST[@]}"; do
        [[ "$e" == "$needle" ]] && return 0
    done
    return 1
}

EXEC_DISPLAY=$(IFS=','; echo "${EXEC_LIST[*]}")
echo "======================================================================"
echo "E16 (multi-model): [${EXEC_DISPLAY}]  compile=${COMPILE:-off}"
echo "  LeNet/MNIST + ResNet18/CIFAR-10 + ResNet50/CIFAR-100"
echo "======================================================================"

# ─── Sequential ───

if should_run seq; then
    echo -e "\n[1/${#EXEC_LIST[@]}] $EXP --exec seq"
    # Make sure GPU is in DEFAULT mode (no MPS) so the seq run is unaffected
    sudo nvidia-smi -i $GPU -c DEFAULT 2>/dev/null || true
    python -m experiments.cli --exp $EXP --exec seq --seed $SEED $COMPILE
fi

# ─── MPS multiprocess ───

if should_run mp; then
    echo -e "\n[mp leg] $EXP --exec mp  (requires GPU in EXCLUSIVE_PROCESS for MPS)"
    sudo nvidia-smi -i $GPU -c EXCLUSIVE_PROCESS 2>/dev/null || \
        echo "[WARN] Could not set compute mode (may need sudo). Continuing..."
    python -m experiments.cli --exp $EXP --exec mp --seed $SEED $COMPILE
    # Restore DEFAULT for ray + unifiednn legs
    sudo nvidia-smi -i $GPU -c DEFAULT 2>/dev/null || \
        echo "[WARN] Could not restore compute mode."
fi

# ─── Ray ───

if should_run ray; then
    echo -e "\n[ray leg] $EXP --exec ray"
    # Ray needs DEFAULT compute mode (multi-worker CUDA acquire)
    sudo nvidia-smi -i $GPU -c DEFAULT 2>/dev/null || true
    python -m experiments.cli --exp $EXP --exec ray --seed $SEED $COMPILE
fi

# ─── UnifiedNN (single process, falls back to UnifiedTrainerPerModel for E16) ───

if should_run unifiednn; then
    echo -e "\n[unifiednn leg] $EXP --exec unifiednn"
    python -m experiments.cli --exp $EXP --exec unifiednn --seed $SEED $COMPILE
fi

echo -e "\n======================================================================"
echo "E16 complete. Results in runs/master_groups.csv (rows where exp_id=E16)"
echo "======================================================================"
