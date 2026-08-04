#!/usr/bin/env bash
# Unattended re-run of the BASE comparison (seq + mp + ray) on the cu130 stack.
#
# Runs N full passes (default 3) so every cell gets repeats for error bars, with
# PER-UNIT fault tolerance: a single failed experiment is logged and skipped, it
# does NOT abort the rest of the campaign.
#
# Scope (matches the version-consolidation plan):
#   seq  E01-E15  x {nc, compile}
#   mp   E01-E15  x {nc, compile}          (GPU in EXCLUSIVE_PROCESS)
#   ray  E01-E11  x {nc, compile}          (ensemble + CV, no scheduler)
#   ray  E12-E15  x {fifo,asha,hyperband,median} x {nc, compile}   (HPO)
# => 114 units per pass.
#
# Does NOT run unifiednn / ablation / E16 / E17 on purpose: the ablation stays on
# cu126 and is fixed later by filtering, not by re-running.
#
# Usage (on the GPU VM, from anywhere):
#   # recommended — survives SSH disconnect, reattach with `tmux attach -t rerun`:
#   tmux new -s rerun 'bash scripts/run_rerun_cu130.sh'
#
#   # or fully detached:
#   PASSES=3 nohup bash scripts/run_rerun_cu130.sh >/dev/null 2>&1 &
#
#   # sanity-check the plan without running anything:
#   DRY_RUN=1 bash scripts/run_rerun_cu130.sh
#
# Monitor:  tail -f runs/rerun_logs/rerun_cu130_*.log
# Env vars: PASSES (default 3), SEED (42), GPU (0), DRY_RUN (0)

set -uo pipefail   # NOT -e: per-unit failures are handled explicitly below.

# ── config ──────────────────────────────────────────────────────────────────
PASSES="${PASSES:-3}"
SEED="${SEED:-42}"
GPU="${GPU:-0}"
DRY_RUN="${DRY_RUN:-0}"
RESUME="${RESUME:-1}"                                   # 1 = skip cells already at PASSES clean rows
CAMPAIGN_CUTOFF="${CAMPAIGN_CUTOFF:-20260804_005658}"   # rows with timestamp >= this = current cu130 campaign
SCHEDULERS=(fifo asha hyperband median)

# ── locate + enter repo root (this script lives in scripts/) ─────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# ── activate venv if not already active ──────────────────────────────────────
if [[ -z "${VIRTUAL_ENV:-}" && -f venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source venv/bin/activate
fi

# ── logging ──────────────────────────────────────────────────────────────────
mkdir -p runs/rerun_logs
RUN_TS="$(date +%Y%m%d_%H%M%S)"
LOG="runs/rerun_logs/rerun_cu130_${RUN_TS}.log"        # orchestration milestones
CLILOG="runs/rerun_logs/rerun_cu130_${RUN_TS}.cli.log" # full experiment output
FAILLOG="runs/rerun_logs/rerun_cu130_${RUN_TS}.failures.log"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

TOTAL=0; OK=0; FAIL=0; PASS=0; SKIP=0
MASTER="runs/master_groups.csv"

# ── compute-mode switch (MPS needs EXCLUSIVE_PROCESS; ray/seq need DEFAULT) ────
set_mode() {  # $1 = EXCLUSIVE_PROCESS | DEFAULT
    if [[ "$DRY_RUN" == 1 ]]; then echo "    (dry) sudo nvidia-smi -i $GPU -c $1"; return; fi
    sudo -n nvidia-smi -i "$GPU" -c "$1" >>"$CLILOG" 2>&1 \
        || log "WARN: could not set compute mode to $1"
}

# ── run one experiment unit (log + count, never aborts the campaign) ─────────
# Count clean campaign rows already recorded for a cell (exp/exec/compile/scheduler).
# Used by resume so an interrupted campaign continues instead of re-doing done cells.
_cell_done_count() {  # $1=exp $2=exec $3=compile(True/False) $4=scheduler(- if none)
    awk -F, -v e="$1" -v x="$2" -v c="$3" -v s="$4" -v cut="$CAMPAIGN_CUTOFF" \
        'NR>1 && $2==e && $3==x && $4==c && ($10==""?"-":$10)==s && $18>=cut {n++}
         END {print n+0}' "$MASTER" 2>/dev/null || echo 0
}

run_unit() {  # $@ = cli args (seed appended automatically)
    TOTAL=$((TOTAL + 1))
    # Derive cell identity from the CLI args for resume bookkeeping.
    local exp="" exec_="" comp="False" sched="-" prev="" a
    for a in "$@"; do
        case "$prev" in
            --exp) exp="$a" ;;
            --exec) exec_="$a" ;;
            --scheduler) sched="$a" ;;
        esac
        [[ "$a" == "--compile" ]] && comp="True"
        prev="$a"
    done
    # Resume skips PER PASS: in pass p, skip cells that already have >= p clean
    # rows (so pass 1 skips cells already done once, and each cell is topped up to
    # PASSES total). Comparing against PASSES globally would re-run in pass 1
    # every cell that isn't already at PASSES, over-producing rows.
    if [[ "$RESUME" == 1 ]]; then
        local have; have="$(_cell_done_count "$exp" "$exec_" "$comp" "$sched")"
        if [[ "${have:-0}" -ge "$PASS" ]]; then
            SKIP=$((SKIP + 1)); log "== skip [$TOTAL] pass $PASS (have ${have}>=${PASS}): $*"; return
        fi
    fi
    if [[ "$DRY_RUN" == 1 ]]; then echo "    (dry) python -m core.cli $* --seed $SEED"; return; fi
    log ">>> [$TOTAL] python -m core.cli $*"
    if python -m core.cli "$@" --seed "$SEED" >>"$CLILOG" 2>&1; then
        OK=$((OK + 1))
    else
        FAIL=$((FAIL + 1))
        log "    !! FAILED (see $CLILOG): $*"
        echo "pass=$PASS $*" >>"$FAILLOG"
    fi
}

# ── pre-flight: fail fast instead of hanging overnight ───────────────────────
preflight() {
    log "===== PRE-FLIGHT ====="
    local tv
    tv="$(python -c 'import torch; print(torch.__version__)' 2>/dev/null)" \
        || { log "FATAL: cannot import torch (venv active?)"; exit 1; }
    log "torch = $tv"
    if [[ "$tv" != *"+cu130"* ]]; then
        log "FATAL: torch is not a +cu130 build (got '$tv'). Reinstall with the cu130"
        log "       index before launching, or this run consolidates the wrong stack."
        exit 1
    fi
    nvidia-smi -i "$GPU" --query-gpu=name,driver_version --format=csv,noheader \
        | tee -a "$LOG" || { log "FATAL: nvidia-smi failed"; exit 1; }
    # Critical for unattended: sudo must NOT prompt, or the whole run blocks.
    if ! sudo -n nvidia-smi -i "$GPU" -c DEFAULT >/dev/null 2>&1; then
        log "FATAL: 'sudo -n nvidia-smi -c' needs a password — an unattended run WILL hang."
        log "       Grant passwordless sudo, e.g. in /etc/sudoers.d/nvidia-smi:"
        log "         $(whoami) ALL=(root) NOPASSWD: /usr/bin/nvidia-smi"
        exit 1
    fi
    log "prefetching datasets ..."
    if [[ "$DRY_RUN" != 1 ]]; then
        python scripts/prefetch_datasets.py >>"$CLILOG" 2>&1 \
            || log "WARN: prefetch failed; datasets will download on demand"
    fi
    log "===== PRE-FLIGHT OK ====="
}

# ── one full pass over the base comparison ───────────────────────────────────
one_pass() {
    PASS="$1"
    log "########## PASS $PASS / $PASSES ##########"

    # seq — DEFAULT mode
    set_mode DEFAULT
    for e in $(seq -w 1 15); do
        for c in nc compile; do
            local cmd=(--exp "E$e" --exec seq)
            [[ "$c" == compile ]] && cmd+=(--compile)
            run_unit "${cmd[@]}"
        done
    done

    # mp — EXCLUSIVE_PROCESS mode (MPS)
    export PATH="/usr/sbin:$PATH"
    set_mode EXCLUSIVE_PROCESS
    for e in $(seq -w 1 15); do
        for c in nc compile; do
            local cmd=(--exp "E$e" --exec mp)
            [[ "$c" == compile ]] && cmd+=(--compile)
            run_unit "${cmd[@]}"
        done
    done

    # ray ensemble + CV (E01-E11) — DEFAULT mode, no scheduler
    set_mode DEFAULT
    for e in $(seq -w 1 11); do
        for c in nc compile; do
            local cmd=(--exp "E$e" --exec ray)
            [[ "$c" == compile ]] && cmd+=(--compile)
            run_unit "${cmd[@]}"
        done
    done

    # ray HPO (E12-E15) — DEFAULT mode, 4 schedulers x 2 compile
    for e in 12 13 14 15; do
        for s in "${SCHEDULERS[@]}"; do
            for c in nc compile; do
                local cmd=(--exp "E$e" --exec ray --scheduler "$s")
                [[ "$c" == compile ]] && cmd+=(--compile)
                run_unit "${cmd[@]}"
            done
        done
    done
}

# ── main ─────────────────────────────────────────────────────────────────────
log "==============================================================="
log "cu130 re-run | passes=$PASSES seed=$SEED gpu=$GPU dry_run=$DRY_RUN resume=$RESUME"
log "expected units: $((114 * PASSES))  (114/pass; resume skips cells already at $PASSES rows since $CAMPAIGN_CUTOFF)"
log "log=$LOG"
log "==============================================================="

preflight

START="$(date +%s)"
for p in $(seq 1 "$PASSES"); do
    one_pass "$p"
done
END="$(date +%s)"

set_mode DEFAULT   # leave the GPU in a clean state

log "########## SUMMARY ##########"
log "elapsed: $(( (END - START) / 3600 ))h $(( ((END - START) % 3600) / 60 ))m"
log "units: total=$TOTAL ok=$OK fail=$FAIL skipped(done)=$SKIP"
if [[ "$FAIL" -gt 0 ]]; then
    log "FAILED units listed in: $FAILLOG"
    exit 1
fi
log "all units completed."
