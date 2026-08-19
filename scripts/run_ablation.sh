#!/usr/bin/env bash
# Ablación del Modelo Unificado — 6 experiments × 6 configs = 36 runs total.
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
# executor='unified_model'.  Read ``unn_features`` + ``compile`` columns to
# identify each config.
#
# Passes: PASSES=N repite la sweep completa N veces con la MISMA semilla, igual
# que la campaña base. Las repeticiones son idénticas a
# propósito: la varianza que interesa es la del sistema, no la de la
# inicialización. Con N>1 la ablación deja de ser n=1 y admite media ± desvío,
# que es lo que hace falta para sostener afirmaciones como el aporte de streams.
# Al final de cada pasada se commitean y pushean los artefactos (ver
# scripts/sync_runs.sh).
#
# Usage:
#   PASSES=3 fugue campaign ablation         # sweep completa, 3 pasadas (108 runs)
#   RESUME=0 fugue campaign ablation         # rehace todo, aunque ya haya filas
#   ABLATION_CUTOFF=... fugue campaign ablation   # qué campaña cuenta como "ya hecho"
#   fugue campaign ablation                  # all 6 groups (36 runs)
#   fugue campaign ablation A                # E16 only (6 runs)
#   fugue campaign ablation B                # E17 only (6 runs)
#   fugue campaign ablation C                # E06 only (6 runs)
#   fugue campaign ablation D                # E01 only (6 runs)
#   fugue campaign ablation E                # E12 only (6 runs)
#   fugue campaign ablation F                # E15 only (6 runs)
#   fugue campaign ablation A,B              # heterogeneous only (12 runs)
#   fugue campaign ablation C,D              # purely homogeneous only (12 runs)
#   fugue campaign ablation E,F              # structurally homogeneous (HPO) only (12 runs)

set -euo pipefail

ABLATION_GROUPS="${1:-A,B,C,D,E,F}"
SEED="${SEED:-42}"
PASSES="${PASSES:-1}"
RESUME="${RESUME:-1}"
# Qué filas del CSV maestro cuentan como trabajo ya hecho de ESTA campaña.
# Tiene que dejar fuera dos cosas:
#   1. La ablación de mayo de 2026, corrida antes de los arreglos de BatchNorm
#      bajo vmap y de sincronización de streams — justo las ramas que se miden.
#   2. El rerun del Modelo Unificado en T4 (terminó el 12/08/2026 08:05 UTC). Comparte
#      exp_id con los grupos C-F y usa las mismas firmas que los configs C+FL
#      (vf:1,s:1,fl:1) y D+FL (vf:1,s:0,fl:1), así que sin este corte el resume
#      los daría por hechos y saltearía dos de los seis configs.
ABLATION_CUTOFF="${ABLATION_CUTOFF:-20260812_120000}"
MASTER="runs/master_groups.csv"
# Watchdog: cuántas veces reintentar una celda, cada cuánto mirarla, y cuántas
# observaciones seguidas sin CPU ni GPU hacen falta para declararla colgada.
RETRIES="${RETRIES:-2}"
WATCHDOG_INTERVAL="${WATCHDOG_INTERVAL:-120}"
WATCHDOG_STRIKES="${WATCHDOG_STRIKES:-3}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "$REPO_ROOT/scripts/sync_runs.sh"
# shellcheck source=/dev/null
source "$REPO_ROOT/scripts/campaign_lib.sh"

# Corre una celda de la ablación, salvo que la pasada actual ya esté registrada.
# El resume permite retomar una campaña interrumpida (spot desalojada, VM caída)
# sin repetir lo ya medido ni duplicar filas en el CSV maestro.
run_cell() {  # $1=idx $2=exp $3=desc $4=unn_features $5=compile(True/False) resto=flags CLI
    local idx="$1" exp="$2" desc="$3" feat="$4" comp="$5"
    shift 5

    if [[ "$RESUME" == "1" ]]; then
        local have
        have="$(cell_done_count "$exp" "$comp" "$feat" "$ABLATION_CUTOFF" "$MASTER")"
        if [[ "${have:-0}" -ge "$PASS" ]]; then
            echo -e "\n[$idx/6] $exp  $desc — ya hay ${have} corrida(s) >= pasada ${PASS}, se omite"
            return
        fi
    fi

    echo -e "\n[$idx/6] $exp  $desc"
    local intento
    for (( intento=1; intento<=RETRIES; intento++ )); do
        fugue run --exp "$exp" --exec unified_model --unified-model-baseline \
            --seed "$SEED" "$@" &
        local pid=$!
        _watchdog "$pid" &
        local wd=$!
        local rc=0
        wait "$pid" || rc=$?
        # El watchdog sale solo cuando muere el proceso que vigila, así que
        # estos dos suelen fallar. Sin `|| true` el `set -e` del script lo
        # aborta en silencio apenas termina la primera celda.
        kill "$wd" 2>/dev/null || true
        wait "$wd" 2>/dev/null || true

        if [[ $rc -eq 0 ]]; then return; fi
        echo "  intento ${intento}/${RETRIES} terminó con código ${rc}" >&2
        sleep 20
    done
    echo "AVISO: ${exp} ${desc} falló ${RETRIES} veces; se sigue con la próxima celda" >&2
}

# Mata la celda si se cuelga. El 13/08/2026 una de E15 quedó 2 h 18 sin
# consumir CPU: el Modelo Unificado crea un DataLoader por bucket en el mismo proceso, y
# al forkear los workers del siguiente el hijo puede heredar tomados los locks
# de los hilos del anterior (pin_memory, QueueFeeder). El padre espera datos y
# los workers esperan índices.
#
# Cuelgue = tiempo de CPU congelado Y GPU sin actividad. Exigir ambas cosas
# importa: sólo la CPU da falsos positivos mientras torch.compile compila, y
# sólo la GPU los daría en cada fase de carga de datos.
_watchdog() {
    local pid=$1 cpu_prev="" quietas=0
    while kill -0 "$pid" 2>/dev/null; do
        sleep "$WATCHDOG_INTERVAL"
        local cpu gpu
        cpu=$(ps -o time= -p "$pid" 2>/dev/null | tr -d ' ')
        gpu=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
        if [[ -n "$cpu" && "$cpu" == "$cpu_prev" && "${gpu:-1}" -eq 0 ]]; then
            quietas=$((quietas + 1))
            if (( quietas >= WATCHDOG_STRIKES )); then
                echo "WATCHDOG: proceso $pid colgado (cpu=$cpu gpu=${gpu}%), lo mato" >&2
                pkill -9 -P "$pid" 2>/dev/null
                kill -9 "$pid" 2>/dev/null
                return
            fi
        else
            quietas=0
        fi
        cpu_prev="$cpu"
    done
}

run_ablation() {
    local exp=$1
    echo ""
    echo "======================================================================"
    echo "Ablation: $exp (Modelo Unificado, 6 configs) — pasada $PASS/$PASSES"
    echo "======================================================================"

    run_cell 1 "$exp" "A: baseline (paper-equivalent, all extensions OFF)" \
        "vf:0,s:0,fl:0" False

    run_cell 2 "$exp" "B: +vmap (vectorized forward, single batched kernel)" \
        "vf:1,s:0,fl:0" False --enable-vectorized-fwd

    run_cell 3 "$exp" "C: +streams" \
        "vf:1,s:1,fl:0" False --enable-vectorized-fwd --enable-streams

    run_cell 4 "$exp" "C+FL: +streams +fused_loss (terminal: streams branch)" \
        "vf:1,s:1,fl:1" False --enable-vectorized-fwd --enable-streams --enable-fused-loss

    run_cell 5 "$exp" "D: +compile (no fused_loss; isolates compile vs FL)" \
        "vf:1,s:0,fl:0" True --enable-vectorized-fwd --compile

    run_cell 6 "$exp" "D+FL: +compile +fused_loss (terminal: compile branch)" \
        "vf:1,s:0,fl:1" True --enable-vectorized-fwd --enable-fused-loss --compile

    # Sincronizar por grupo y no por pasada: E16 y E17 solos son 10 h de las 13.5
    # que dura una pasada, y esa es la ventana en la que un fallo de la VM se
    # llevaría trabajo ya medido.
    sync_runs "ablacion ${exp} (pasada ${PASS}/${PASSES})" || \
        echo "AVISO: falló la sincronización de ${exp}; revisar antes de seguir" >&2
}

echo "======================================================================"
echo "Ablación del Modelo Unificado — groups: [${ABLATION_GROUPS}] passes: ${PASSES}"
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

done

echo ""
echo "======================================================================"
echo "Ablation complete ($((36 * PASSES)) runs). Results in runs/master_groups.csv."
echo "Filter rows: exp_id IN ('E01','E06','E12','E15','E16','E17') AND executor='unified_model'."
echo "Read ``unn_features`` + ``compile`` columns to identify each config."
echo "======================================================================"
