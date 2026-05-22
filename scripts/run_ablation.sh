#!/usr/bin/env bash
# UnifiedNN ablation study — 4 experiments, 6 configs each, 24 runs total.
#
# Designed to run on an L4 (24 GB) for hardware consistency across all groups.
# Results from E01-E15 on T4 are the main study; this is a separate ablation.
#
# Groups:
#   A — E16: heterogeneous multi-model (LeNet/MNIST, ResNet18/CIFAR-10,
#             ResNet50/CIFAR-100). 3 buckets K=1. vf/streams contribute via
#             inter-bucket overlap; fused ops apply per bucket.
#   B — E17: paper workload (requires >= 24 GB VRAM for XLM-RoBERTa 278M).
#             Direct comparison vs Taki et al. 2024.
#   C — E06: small homogeneous ensemble (MLP/CaliforniaHousing, K=15).
#             Maximum bucket size — all extensions active at full.
#   D — E01: medium homogeneous ensemble (ResNet18/CIFAR-10, K=3).
#             Representative typical-use case.
#
# Incremental ablation design (6 configs per experiment):
#
#   1. baseline           — all extensions OFF. Paper-equivalent design
#                           (epoch-level RR, no vmap, no streams, no fused loss).
#   2. +VectorizedFwd     — add torch.vmap forward (single batched kernel, K>1).
#   3. +VectorizedFwd     — add inter-bucket ambient CUDA streams.
#      +Streams
#   4. +VectorizedFwd     — add fused loss (vectorised CE/MSE kernel).
#      +Streams+FusedLoss
#   5. full (no compile)  — add batch-level round-robin. All 4 extension
#                           flags ON; streams active.
#   6. full+compile       — add torch.compile (CUDA Graphs). Streams are
#                           disabled internally (incompatible with graph
#                           capture); compile replaces them.
#
# Filter results: exp_id IN ('E16','E17','E06','E01') AND executor='unifiednn'.
# Read ``unn_features`` + ``compile`` columns to identify each config.
#
# Usage:
#   ./run_ablation.sh                  # all 4 groups (24 runs)
#   ./run_ablation.sh A                # E16 only (6 runs)
#   ./run_ablation.sh B                # E17 only (6 runs)
#   ./run_ablation.sh C                # E06 only (6 runs)
#   ./run_ablation.sh D                # E01 only (6 runs)
#   ./run_ablation.sh A,B              # heterogeneous only (12 runs)
#   ./run_ablation.sh C,D              # homogeneous only (12 runs)

set -euo pipefail

ABLATION_GROUPS="${1:-A,B,C,D}"
SEED=42

run_ablation() {
    local exp=$1
    echo ""
    echo "======================================================================"
    echo "Ablation: $exp (UnifiedNN, 6 configs)"
    echo "======================================================================"

    echo -e "\n[1/6] $exp  baseline (all extensions OFF, paper-equivalent)"
    python -m experiments.cli --exp $exp --exec unifiednn --unifiednn-baseline --seed $SEED

    echo -e "\n[2/6] $exp  +VectorizedFwd: vmap forward (single batched kernel)"
    python -m experiments.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --seed $SEED

    echo -e "\n[3/6] $exp  +VectorizedFwd+Streams: add inter-bucket ambient streams"
    python -m experiments.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --enable-streams --seed $SEED

    echo -e "\n[4/6] $exp  +VectorizedFwd+Streams+FusedLoss: add fused loss"
    python -m experiments.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --enable-streams --enable-fused-loss --seed $SEED

    echo -e "\n[5/6] $exp  full (no compile): all 4 extensions ON"
    python -m experiments.cli --exp $exp --exec unifiednn --seed $SEED

    echo -e "\n[6/6] $exp  full+compile: all extensions + torch.compile (streams disabled internally)"
    python -m experiments.cli --exp $exp --exec unifiednn --compile --seed $SEED
}

echo "======================================================================"
echo "UnifiedNN incremental ablation — groups: [${ABLATION_GROUPS}]"
echo "======================================================================"

if [[ "$ABLATION_GROUPS" == *"A"* ]]; then
    run_ablation E16
fi

if [[ "$ABLATION_GROUPS" == *"B"* ]]; then
    run_ablation E17
fi

if [[ "$ABLATION_GROUPS" == *"C"* ]]; then
    run_ablation E06
fi

if [[ "$ABLATION_GROUPS" == *"D"* ]]; then
    run_ablation E01
fi

echo ""
echo "======================================================================"
echo "Ablation complete. Results in runs/master_groups.csv."
echo "Filter rows: exp_id IN ('E16','E17','E06','E01') AND executor='unifiednn'."
echo "Read ``unn_features`` + ``compile`` columns to identify each config."
echo "======================================================================"
