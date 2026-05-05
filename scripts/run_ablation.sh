#!/usr/bin/env bash
# UnifiedNN ablation study for E16 (Group A) and/or E17 (Group B).
#
# Each experiment runs 7 configurations isolating the contribution of every
# extension over our paper-equivalent baseline:
#
#   1. full        — all 5 extensions ON (streams, fused_loss, fused_optimizer,
#                    batch_rr, compile). Default behaviour.
#   2. baseline    — all 5 extensions OFF. Approximates the original UnifiedNN
#                    paper design (epoch-level RR, no streams, no fused ops,
#                    no graph capture).
#   3. +streams        — baseline + CUDA streams in MultiModel.
#   4. +fused_loss     — baseline + vectorised cross-entropy / MSE.
#   5. +fused_optimizer— baseline + fused/foreach optimizer kernel.
#   6. +batch_rr       — baseline + batch-level round-robin (vs epoch-level).
#   7. +compile        — baseline + torch.compile.
#
# Combined with full + baseline this lets you measure each extension's
# isolated contribution on the same hardware (an internal ablation, not a
# cross-paper comparison). Filter the resulting rows in
# runs/master_groups.csv by exp_id IN ('E16','E17') AND executor='unifiednn'
# and read the ``unn_features`` column to identify each run.
#
# Usage:
#   ./run_ablation.sh                  # both E16 + E17 (14 runs total)
#   ./run_ablation.sh A                # only E16 (Group A), 7 runs
#   ./run_ablation.sh B                # only E17 (Group B), 7 runs
#   ./run_ablation.sh A,B              # both, explicit
#
# Note: E17 (Group B) requires GPU with >= 24 GB VRAM (XLM-RoBERTa is 278M).
# Both experiments use paper hyperparameters; expect long wall-clock on A100.

set -euo pipefail

GROUPS="${1:-A,B}"
SEED=42

run_ablation() {
    local exp=$1
    echo ""
    echo "======================================================================"
    echo "Ablation: $exp (UnifiedNN, 7 configs)"
    echo "======================================================================"

    echo -e "\n[1/7] $exp  full (all extensions ON)"
    python -m experiments.cli --exp $exp --exec unifiednn --compile --seed $SEED

    echo -e "\n[2/7] $exp  baseline (all extensions OFF, paper-equivalent)"
    python -m experiments.cli --exp $exp --exec unifiednn --unifiednn-baseline --seed $SEED

    echo -e "\n[3/7] $exp  baseline + streams"
    python -m experiments.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-streams --seed $SEED

    echo -e "\n[4/7] $exp  baseline + fused_loss"
    python -m experiments.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-fused-loss --seed $SEED

    echo -e "\n[5/7] $exp  baseline + fused_optimizer"
    python -m experiments.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-fused-optimizer --seed $SEED

    echo -e "\n[6/7] $exp  baseline + batch_rr"
    python -m experiments.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-batch-rr --seed $SEED

    echo -e "\n[7/7] $exp  baseline + compile"
    python -m experiments.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --compile --seed $SEED
}

echo "======================================================================"
echo "UnifiedNN extension ablation — groups: [${GROUPS}]"
echo "======================================================================"

if [[ "$GROUPS" == *"A"* ]]; then
    run_ablation E16
fi

if [[ "$GROUPS" == *"B"* ]]; then
    run_ablation E17
fi

echo ""
echo "======================================================================"
echo "Ablation complete. Results in runs/master_groups.csv."
echo "Filter rows: exp_id IN ('E16','E17') AND executor='unifiednn'."
echo "Read column ``unn_features`` (e.g. 's:1,fl:0,fo:0,br:0') to identify each run."
echo "======================================================================"
