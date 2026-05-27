#!/usr/bin/env bash
# Compile-branch fill-in for the existing ablation sweep.
#
# Adds only the missing D and D+FL tiers for the six ablation experiments
# (E01, E06, E12, E15, E16, E17).  A/B/C are already in master_groups.csv
# from earlier ablation runs; this script avoids redoing them.
#
#   D    : +vmap +compile                 (tests whether compile needs FL)
#   D+FL : +vmap +compile +fused_loss     (full compile branch)
#
# 12 runs total.  Estimated L4 wall-clock: ~3.5 h (E16 + E17 dominate).
#
# After this completes, the master_groups.csv has the complete 5-tier ladder
# for all 6 experiments and ``figs.gen_ablation`` can produce the final plots
# and table without re-running A/B/C.

set -euo pipefail

SEED=42

run_compile_branch() {
    local exp=$1
    echo ""
    echo "======================================================================"
    echo "Compile branch: $exp (2 configs)"
    echo "======================================================================"

    echo -e "\n[1/2] $exp  D: +vmap +compile (no fused_loss)"
    python -m core.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --compile --seed $SEED

    echo -e "\n[2/2] $exp  D+FL: +vmap +compile +fused_loss"
    python -m core.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --enable-fused-loss --compile --seed $SEED
}

echo "======================================================================"
echo "UnifiedNN compile-branch ablation (D, D+FL) — 6 experiments × 2 = 12 runs"
echo "======================================================================"

# Order: cheapest first so an early failure stops before the expensive ones.
for exp in E06 E15 E01 E12 E17 E16; do
    run_compile_branch $exp
done

echo ""
echo "======================================================================"
echo "Compile-branch complete.  Filter master_groups.csv by:"
echo "  exp_id IN ('E01','E06','E12','E15','E16','E17')"
echo "  AND executor='unifiednn' AND compile='True'"
echo "  AND unn_features IN ('vf:1,s:0,fl:0', 'vf:1,s:0,fl:1')"
echo "======================================================================"
