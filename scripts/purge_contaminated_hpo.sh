#!/usr/bin/env bash
# Remove the contaminated HPO-ray rows (CIFAR re-download artifact + smoke tests)
# from the master CSVs so the resume re-runs them clean.
#
# Contaminated = exp in E12..E15 AND executor == ray AND timestamp >= CUTOFF
# (produced during the current cu130 campaign, before the data-path fix).
# seq / mp / ray-ensemble / ray-CV rows are kept (never contaminated).
#
# Preview by default; --apply rewrites the CSVs (timestamped backup made first).
#   bash scripts/purge_contaminated_hpo.sh            # preview only
#   bash scripts/purge_contaminated_hpo.sh --apply    # back up + delete

set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.." || exit 1

CUT="${CAMPAIGN_CUTOFF:-20260804_005658}"
G="runs/master_groups.csv"
I="runs/master_individual.csv"
APPLY=0
[[ "${1:-}" == "--apply" ]] && APPLY=1

echo "cutoff = $CUT   (contaminated = E12-E15 + executor=ray + timestamp >= cutoff)"

echo "=== groups to DELETE (exp exec compile scheduler T_group timestamp) ==="
awk -F, -v cut="$CUT" \
    'NR>1 && $2 ~ /^E1[2-5]$/ && $3=="ray" && $18>=cut {print $2, $3, $4, $10, $11, $18}' "$G"
NG=$(awk -F, -v cut="$CUT" \
    'NR>1 && $2 ~ /^E1[2-5]$/ && $3=="ray" && $18>=cut {n++} END{print n+0}' "$G")
echo "groups to delete: $NG   (kept: $(( $(wc -l < "$G") - 1 - NG )))"

# group_ids of contaminated groups -> used to drop matching individual rows
awk -F, -v cut="$CUT" \
    'NR>1 && $2 ~ /^E1[2-5]$/ && $3=="ray" && $18>=cut {print $1}' "$G" | sort -u > /tmp/contam_gids.txt
NI=$(awk -F, 'NR==FNR{b[$1]=1;next} FNR>1 && ($1 in b){n++} END{print n+0}' /tmp/contam_gids.txt "$I")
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
    'NR==1 || !($2 ~ /^E1[2-5]$/ && $3=="ray" && $18>=cut)' "$G" > "${G}.tmp" && mv "${G}.tmp" "$G"
awk -F, 'NR==FNR{b[$1]=1;next} FNR==1 || !($1 in b)' /tmp/contam_gids.txt "$I" > "${I}.tmp" && mv "${I}.tmp" "$I"

echo "DONE. groups now: $(( $(wc -l < "$G") - 1 ))  individual now: $(( $(wc -l < "$I") - 1 )) data rows"
