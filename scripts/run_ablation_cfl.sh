#!/usr/bin/env bash
# UnifiedNN ablation — config C+FL: vmap + streams + fused_loss.
#
# This config slots between C (+streams) and D (+compile) in the ablation tree,
# isolating the contribution of fused_loss independent of torch.compile:
#
#   B (+vmap)
#   ├── C  (+streams,          fl:0)   ← already in run_ablation.sh
#   ├── C+FL (+streams,        fl:1)   ← this script
#   └── D  (+compile,          fl:0)
#       └── D+FL (+compile+fl, fl:1)
#
# Runs across the 6 ablation experiments (same set as run_ablation.sh):
#   Heterogéneos:            E16, E17
#   Homogéneos estructurales: E12, E15
#   Homogéneos puros:         E06, E01
#
# Usage:
#   ./run_ablation_cfl.sh            # all 6 experiments
#   ./run_ablation_cfl.sh E16        # single experiment

set -euo pipefail

EXPERIMENTS="${1:-E16 E17 E12 E15 E06 E01}"
SEED=42

echo "======================================================================"
echo "UnifiedNN ablation — C+FL: vmap + streams + fused_loss"
echo "Experiments: [${EXPERIMENTS}]"
echo "======================================================================"

for exp in $EXPERIMENTS; do
    echo ""
    echo "----------------------------------------------------------------------"
    echo "C+FL: $exp  (+vmap +streams +fused_loss)"
    echo "----------------------------------------------------------------------"
    python -m core.cli --exp "$exp" --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --enable-streams --enable-fused-loss --seed $SEED
done

echo ""
echo "======================================================================"
echo "Done. Filter rows: exp_id IN ('E01','E06','E12','E15','E16','E17')"
echo "AND executor='unifiednn' AND unn_features='vf:1,s:1,fl:1'."
echo "======================================================================"
