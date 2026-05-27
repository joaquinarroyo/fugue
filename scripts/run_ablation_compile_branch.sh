#!/usr/bin/env bash
# Compile-branch fill-in for the existing ablation sweep.
#
# After the legacy ``master_groups.csv`` migration that normalised
# ``s:1`` → ``s:0`` on every ``compile=True`` row (streams are runtime-disabled
# when compile captures a CUDA Graph), the existing E+c data already matches
# the new ``D+FL`` query (``vf:1,s:0,fl:1`` with ``compile=True``).
#
# Only the **D** tier is missing: ``vmap + compile`` without ``fused_loss``.
# This script runs it once per experiment to test whether ``fused_loss`` is a
# structural prerequisite for ``compile`` or whether ``compile`` stands on its
# own.
#
#   D : --enable-vectorized-fwd --compile          (vmap + compile, no FL)
#
# 6 runs total.  Estimated L4 wall-clock: ~1.5 h (E16 + E17 dominate).
#
# Expected outcomes:
#   * D errors / CUDA-Graph capture fails  → FL is mandatory under compile.
#   * D >> D+FL wall-clock                 → FL is mandatory in practice
#                                            (re-capture per epoch is slow).
#   * D ≈ D+FL                             → FL is no-op under compile and
#                                            can be dropped from the design.

set -euo pipefail

SEED=42

run_d() {
    local exp=$1
    echo ""
    echo "======================================================================"
    echo "[$exp] D: vmap + compile (no fused_loss)"
    echo "======================================================================"
    python -m core.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --compile --seed $SEED
}

echo "======================================================================"
echo "UnifiedNN compile-branch fill-in (D only) — 6 runs"
echo "======================================================================"

# Order: cheapest first so an early failure stops before the expensive ones.
for exp in E06 E15 E01 E12 E17 E16; do
    run_d $exp
done

echo ""
echo "======================================================================"
echo "D complete. Filter master_groups.csv by:"
echo "  exp_id IN ('E01','E06','E12','E15','E16','E17')"
echo "  AND executor='unifiednn' AND compile='True'"
echo "  AND unn_features='vf:1,s:0,fl:0'"
echo "======================================================================"
