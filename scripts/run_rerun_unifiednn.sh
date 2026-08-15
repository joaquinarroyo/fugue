#!/usr/bin/env bash
# Unattended re-run of UnifiedNN (full-features config) on T4, cu130 stack.
# 3 passes × E01-E15 × {no-compile, compile} = 90 cells.
#
# UnifiedNN "normal" run = all features enabled:
#   no-compile: vf:1,s:1,fl:1  (vmap + streams + fused_loss)
#   compile:    vf:1,s:0,fl:1  (vmap + fused_loss; streams auto-disabled by compile)
#
# Resume mode: skips cells that already have >= PASS campaign rows.
# Set RESUME=0 to force full re-run.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "$REPO_ROOT/scripts/sync_runs.sh"
# shellcheck source=/dev/null
source "$REPO_ROOT/scripts/campaign_lib.sh"

PASSES="${PASSES:-3}"
RESUME="${RESUME:-1}"
CAMPAIGN_CUTOFF="${CAMPAIGN_CUTOFF:-20260804_005658}"
MASTER="runs/master_groups.csv"
LOG_DIR="runs/logs"
OLOG="$LOG_DIR/rerun_unifiednn.log"
TOTAL=0; OK=0; FAIL=0; PASS=0; SKIP=0

mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$OLOG"; }

# Count campaign rows for a cell (exp / executor=unifiednn / compile / unn_features)
_cell_done_count() {  # $1=exp $2=compile(True/False) $3=unn_features
    cell_done_count "$1" "$2" "$3" "$CAMPAIGN_CUTOFF" "$MASTER"
}

run_unit() {  # exp compile(True/False) unn_features_str extra_cli_flags...
    local exp="$1" comp="$2" feat="$3"
    shift 3
    TOTAL=$((TOTAL + 1))

    if [[ "$RESUME" == 1 ]]; then
        local have; have="$(_cell_done_count "$exp" "$comp" "$feat")"
        if [[ "${have:-0}" -ge "$PASS" ]]; then
            SKIP=$((SKIP + 1))
            log "== skip [$TOTAL] pass $PASS (have ${have}>=${PASS}): $exp unifiednn compile=$comp feat=$feat"
            return
        fi
    fi

    log ">> start [$TOTAL] pass $PASS: $exp unifiednn compile=$comp feat=$feat"
    local cmd="python -m core.cli --exp $exp --exec unifiednn $*"
    log "   cmd: $cmd"

    if $cmd >> "$OLOG" 2>&1; then
        OK=$((OK + 1))
        log "<< ok    [$TOTAL] pass $PASS: $exp unifiednn compile=$comp feat=$feat"
    else
        FAIL=$((FAIL + 1))
        log "!! FAILED [$TOTAL] pass $PASS: $exp unifiednn compile=$comp feat=$feat (exit $?)"
    fi
}

# Verify torch is importable before starting
python -c 'import torch; print("torch", torch.__version__)' \
    || { log "FATAL: cannot import torch"; exit 1; }

log "=== UnifiedNN rerun: PASSES=$PASSES RESUME=$RESUME CUTOFF=$CAMPAIGN_CUTOFF ==="

# Override with EXPS to re-run only part of the suite, e.g. after a fix that
# touches one workload type:  EXPS="E12 E13 E14 E15" ./run_rerun_unifiednn.sh
read -r -a EXPERIMENTS <<< "${EXPS:-E01 E02 E03 E04 E05 E06 E07 E08 E09 E10 E11 E12 E13 E14 E15}"

for (( PASS=1; PASS<=PASSES; PASS++ )); do
    log "====== PASS $PASS / $PASSES ======"

    for exp in "${EXPERIMENTS[@]}"; do
        # No-compile: all features (vmap + streams + fused_loss)
        run_unit "$exp" "False" "vf:1,s:1,fl:1" \
            --enable-vectorized-fwd --enable-streams --enable-fused-loss

        # Compile: vmap + fused_loss (streams auto-disabled by compile)
        run_unit "$exp" "True" "vf:1,s:0,fl:1" \
            --enable-vectorized-fwd --no-enable-streams --enable-fused-loss --compile
    done

    # Subir los artefactos apenas termina la pasada: si la VM muere o se borra,
    # lo ya corrido no se pierde. Ver scripts/sync_runs.sh.
    sync_runs "unifiednn rerun pasada ${PASS}/${PASSES}" || \
        log "AVISO: la sincronizacion de la pasada ${PASS} fallo; revisar antes de seguir"
done

log "=== DONE: total=$TOTAL ok=$OK fail=$FAIL skip=$SKIP ==="
