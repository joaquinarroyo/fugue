#!/usr/bin/env bash
# Remove campaign COMPILE rows (seq/mp/ray) from the master CSVs so the resume
# re-runs them with a cold TorchInductor cache (no cross-run warmup reuse).
#
# Deleted = compile==True AND executor in {seq,mp,ray} AND timestamp >= CUTOFF.
# Kept    = all nc rows (cache-independent; valid as-is) and ALL unifiednn rows
#           (ablation, not part of this re-run).
#
# Preview by default; --apply rewrites the CSVs (timestamped backup made first).
#   bash scripts/purge_compile_campaign.sh            # preview only
#   bash scripts/purge_compile_campaign.sh --apply    # back up + delete

set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.." || exit 1

CUT="${CAMPAIGN_CUTOFF:-20260804_005658}"
G="runs/master_groups.csv"
I="runs/master_individual.csv"
APPLY=0
[[ "${1:-}" == "--apply" ]] && APPLY=1

# match: compile(4)=True, executor(3) in seq/mp/ray, timestamp(18) >= cut
echo "cutoff = $CUT   (delete = compile=True + exec in seq/mp/ray + ts >= cutoff)"
echo "=== groups to DELETE by (exp exec scheduler) counts ==="
awk -F, -v cut="$CUT" \
    'NR>1 && $4=="True" && ($3=="seq"||$3=="mp"||$3=="ray") && $18>=cut {c[$3]++} END{for(k in c) print "  "k": "c[k]}' "$G"
NG=$(awk -F, -v cut="$CUT" \
    'NR>1 && $4=="True" && ($3=="seq"||$3=="mp"||$3=="ray") && $18>=cut {n++} END{print n+0}' "$G")
echo "groups to delete: $NG   (kept: $(( $(wc -l < "$G") - 1 - NG )))"
echo "sanity — nc campaign rows kept: $(awk -F, -v cut="$CUT" 'NR>1 && $4=="False" && ($3=="seq"||$3=="mp"||$3=="ray") && $18>=cut{n++} END{print n+0}' "$G")"
echo "sanity — unifiednn rows kept (untouched): $(awk -F, 'NR>1 && $3=="unifiednn"{n++} END{print n+0}' "$G")"

awk -F, -v cut="$CUT" \
    'NR>1 && $4=="True" && ($3=="seq"||$3=="mp"||$3=="ray") && $18>=cut {print $1}' "$G" | sort -u > /tmp/purge_gids.txt
NI=$(awk -F, 'NR==FNR{b[$1]=1;next} FNR>1 && ($1 in b){n++} END{print n+0}' /tmp/purge_gids.txt "$I")
echo "individual rows to delete: $NI"

if [[ "$APPLY" != 1 ]]; then
    echo ">>> PREVIEW only. Re-run with --apply to delete (backup is made first)."
    exit 0
fi

ts=$(date +%Y%m%d_%H%M%S)
cp "$G" "runs/master_groups.bak_${ts}.csv"
cp "$I" "runs/master_individual.bak_${ts}.csv"
echo "backup: runs/master_groups.bak_${ts}.csv , runs/master_individual.bak_${ts}.csv"

awk -F, -v cut="$CUT" \
    'NR==1 || !($4=="True" && ($3=="seq"||$3=="mp"||$3=="ray") && $18>=cut)' "$G" > "${G}.tmp" && mv "${G}.tmp" "$G"
awk -F, 'NR==FNR{b[$1]=1;next} FNR==1 || !($1 in b)' /tmp/purge_gids.txt "$I" > "${I}.tmp" && mv "${I}.tmp" "$I"

echo "DONE. groups now: $(( $(wc -l < "$G") - 1 ))  individual now: $(( $(wc -l < "$I") - 1 )) data rows"
