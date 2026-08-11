#!/usr/bin/env bash
# UnifiedNN ablation study — 6 experiments × 6 configs = 36 runs total.
#
# Designed to run on an L4 (24 GB) for hardware consistency across all groups.
# Results from E01-E15 on T4 are the main study; this ablation is independent.
#
# Groups (workload categories):
#   Heterogeneous (different architecture per bucket):
#     A — E16: LeNet/MNIST + ResNet18/CIFAR-10 + ResNet50/CIFAR-100,
#              3 buckets K=1.
#     B — E17: paper workload — Transformer + XLM-RoBERTa + VGG16-CBAM,
#              requires >= 24 GB VRAM. Direct comparison vs Taki et al. 2024.
#   Structurally homogeneous (same architecture, different batch_size):
#     E — E12: medium HPO (ResNet18/CIFAR-10, K=6, bs ∈ {64,128}).
#     F — E15: small HPO (MobileNetV3Small/CIFAR-10, K=9, bs ∈ {32,64,128}).
#              Maximum bs variation in the sweep.
#   Purely homogeneous (identical jobs):
#     C — E06: small ensemble (MLP/CaliforniaHousing, K=15).
#     D — E01: medium ensemble (ResNet18/CIFAR-10, K=3).
#
# Branching ablation design (6 configs per experiment):
#
#                A (baseline, paper-equivalent)
#                │
#                B (+vmap)
#               ╱ ╲
#              C   D
#         (+streams) (+compile)
#              │         │
#             C+FL      D+FL
#            (+fl)      (+fl)
#
# fused_loss is the terminal step in both branches: it reduces K Python
# dispatches of the loss step to 1 via an epoch mask (m_i ∈ {0,1}) that
# keeps tensor shape static (K×BS) even when sub-models finish early.
# C vs C+FL and D vs D+FL isolate the fused_loss contribution per branch.
# Streams and compile are mutually exclusive: compile auto-disables streams
# to capture the CUDA Graph.
#
# Filter results: exp_id IN ('E01','E06','E12','E15','E16','E17') AND
# executor='unifiednn'.  Read ``unn_features`` + ``compile`` columns to
# identify each config.
#
# Passes: PASSES=N repite la sweep completa N veces con la MISMA semilla, igual
# que la campaña base (`run_rerun_cu130.sh`). Las repeticiones son idénticas a
# propósito: la varianza que interesa es la del sistema, no la de la
# inicialización. Con N>1 la ablación deja de ser n=1 y admite media ± desvío,
# que es lo que hace falta para sostener afirmaciones como el aporte de streams.
# Al final de cada pasada se commitean y pushean los artefactos (ver
# scripts/sync_runs.sh).
#
# Usage:
#   PASSES=3 ./run_ablation.sh         # sweep completa, 3 pasadas (108 runs)
#   ./run_ablation.sh                  # all 6 groups (36 runs)
#   ./run_ablation.sh A                # E16 only (6 runs)
#   ./run_ablation.sh B                # E17 only (6 runs)
#   ./run_ablation.sh C                # E06 only (6 runs)
#   ./run_ablation.sh D                # E01 only (6 runs)
#   ./run_ablation.sh E                # E12 only (6 runs)
#   ./run_ablation.sh F                # E15 only (6 runs)
#   ./run_ablation.sh A,B              # heterogeneous only (12 runs)
#   ./run_ablation.sh C,D              # purely homogeneous only (12 runs)
#   ./run_ablation.sh E,F              # structurally homogeneous (HPO) only (12 runs)

set -euo pipefail

ABLATION_GROUPS="${1:-A,B,C,D,E,F}"
SEED="${SEED:-42}"
PASSES="${PASSES:-1}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "$REPO_ROOT/scripts/sync_runs.sh"

run_ablation() {
    local exp=$1
    echo ""
    echo "======================================================================"
    echo "Ablation: $exp (UnifiedNN, 6 configs)"
    echo "======================================================================"

    echo -e "\n[1/6] $exp  A: baseline (paper-equivalent, all extensions OFF)"
    python -m core.cli --exp $exp --exec unifiednn --unifiednn-baseline --seed $SEED

    echo -e "\n[2/6] $exp  B: +vmap (vectorized forward, single batched kernel)"
    python -m core.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --seed $SEED

    echo -e "\n[3/6] $exp  C: +streams"
    python -m core.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --enable-streams --seed $SEED

    echo -e "\n[4/6] $exp  C+FL: +streams +fused_loss (terminal: streams branch)"
    python -m core.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --enable-streams --enable-fused-loss --seed $SEED

    echo -e "\n[5/6] $exp  D: +compile (no fused_loss; isolates compile vs FL)"
    python -m core.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --compile --seed $SEED

    echo -e "\n[6/6] $exp  D+FL: +compile +fused_loss (terminal: compile branch)"
    python -m core.cli --exp $exp --exec unifiednn --unifiednn-baseline \
        --enable-vectorized-fwd --enable-fused-loss --compile --seed $SEED
}

echo "======================================================================"
echo "UnifiedNN ablation — groups: [${ABLATION_GROUPS}] passes: ${PASSES}"
echo "======================================================================"

for (( PASS=1; PASS<=PASSES; PASS++ )); do
    echo ""
    echo "###################### PASADA $PASS / $PASSES ######################"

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

    # Subir los artefactos apenas termina la pasada: si la VM muere o se borra,
    # lo ya corrido no se pierde.
    sync_runs "ablacion pasada ${PASS}/${PASSES} (grupos ${ABLATION_GROUPS})" || \
        echo "AVISO: la sincronizacion de la pasada ${PASS} fallo; revisar antes de seguir" >&2
done

echo ""
echo "======================================================================"
echo "Ablation complete ($((36 * PASSES)) runs). Results in runs/master_groups.csv."
echo "Filter rows: exp_id IN ('E01','E06','E12','E15','E16','E17') AND executor='unifiednn'."
echo "Read ``unn_features`` + ``compile`` columns to identify each config."
echo "======================================================================"
