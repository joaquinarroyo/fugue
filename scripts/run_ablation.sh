#!/usr/bin/env bash
# UnifiedNN ablation study — 6 experiments × 5 configs = 30 runs total.
#
# Designed to run on an L4 (24 GB) for hardware consistency across all groups.
# Results from E01-E15 on T4 are the main study; this ablation is independent.
#
# Groups (workload categories):
#   A — E16: heterogeneous architecture (LeNet/MNIST, ResNet18/CIFAR-10,
#             ResNet50/CIFAR-100), 3 buckets K=1.
#   B — E17: paper workload (requires >= 24 GB VRAM for XLM-RoBERTa 278M).
#             Direct comparison vs Taki et al. 2024.
#   C — E06: small homogeneous ensemble (MLP/CaliforniaHousing, K=15).
#   D — E01: medium homogeneous ensemble (ResNet18/CIFAR-10, K=3).
#   E — E12: medium HPO with batch_size variable (ResNet18/CIFAR-10,
#             K=6, bs ∈ {64,128}).  Two same-arch buckets.
#   F — E15: small HPO with batch_size variable (MobileNetV3Small/CIFAR-10,
#             K=9, bs ∈ {32,64,128}).  Maximum bs variation in the sweep.
#
# Branching ablation design (5 configs per experiment):
#
#                A (baseline, paper-equivalent)
#                │
#                B (+vmap)
#               ╱ ╲
#              C   D
#         (+streams) (+compile, no fused_loss)
#                       │
#                       D+FL (+compile +fused_loss)
#
# C terminates the streams branch (overlap inter-bucket via ambient streams).
# D and D+FL terminate the compile branch (CUDA Graph captures a fused kernel
# sequence).  Streams and compile are mutually exclusive: compile auto-disables
# streams to capture the graph.  D vs D+FL tests whether fused_loss is truly a
# prerequisite for compile or whether compile stands on its own.
#
# Filter results: exp_id IN ('E01','E06','E12','E15','E16','E17') AND
# executor='unifiednn'.  Read ``unn_features`` + ``compile`` columns to
# identify each config.
#
# Usage:
#   ./run_ablation.sh                  # all 6 groups (30 runs)
#   ./run_ablation.sh A                # E16 only (5 runs)
#   ./run_ablation.sh B                # E17 only (5 runs)
#   ./run_ablation.sh C                # E06 only (5 runs)
#   ./run_ablation.sh D                # E01 only (5 runs)
#   ./run_ablation.sh E                # E12 only (5 runs)
#   ./run_ablation.sh F                # E15 only (5 runs)
#   ./run_ablation.sh A,B              # heterogeneous arch only (10 runs)
#   ./run_ablation.sh C,D              # homogeneous only (10 runs)
#   ./run_ablation.sh E,F              # heterogeneous bs (HPO) only (10 runs)

set -euo pipefail

ABLATION_GROUPS="${1:-A,B,C,D,E,F}"
SEED=42

run_ablation() {
    local exp=$1
    echo ""
    echo "======================================================================"
    echo "Ablation: $exp (UnifiedNN, 5 configs)"
    echo "======================================================================"

    echo -e "\n[1/5] $exp  A: baseline (paper-equivalent, all extensions OFF)"
    python -m core.cli --exp $exp --exec unifiednn --unifiednn-baseline --seed $SEED

    echo -e "\n[2/5] $exp  B: +vmap (vectorized forward, single batched kernel)"
    python -m core.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --seed $SEED

    echo -e "\n[3/5] $exp  C: +streams (terminal: streams branch)"
    python -m core.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --enable-streams --seed $SEED

    echo -e "\n[4/5] $exp  D: +compile (no fused_loss; tests if compile stands alone)"
    python -m core.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --compile --seed $SEED

    echo -e "\n[5/5] $exp  D+FL: +compile +fused_loss (full compile branch)"
    python -m core.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --enable-fused-loss --compile --seed $SEED
}

echo "======================================================================"
echo "UnifiedNN ablation — groups: [${ABLATION_GROUPS}]"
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

if [[ "$ABLATION_GROUPS" == *"E"* ]]; then
    run_ablation E12
fi

if [[ "$ABLATION_GROUPS" == *"F"* ]]; then
    run_ablation E15
fi

echo ""
echo "======================================================================"
echo "Ablation complete. Results in runs/master_groups.csv."
echo "Filter rows: exp_id IN ('E01','E06','E12','E15','E16','E17') AND executor='unifiednn'."
echo "Read ``unn_features`` + ``compile`` columns to identify each config."
echo "======================================================================"
