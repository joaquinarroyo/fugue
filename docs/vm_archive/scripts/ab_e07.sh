#!/usr/bin/env bash
# A/B directo del costo de los fixes, en la MISMA maquina.
#   viejo = 0faf5b0 (con el bug de BatchNorm, sin sync de streams)
#   nuevo = main    (los dos fixes, variante manual)
# E07 (mobilenet_v3_small, amp=True, ~76s) es el experimento mas corto que
# tiene BatchNorm y AMP, o sea el mas corto que ejercita el fix.
set -uo pipefail
cd ~/Tesina
N="${N:-2}"
source venv/bin/activate
cp runs/master_groups.csv /tmp/ab_mg.bak
cp runs/master_individual.csv /tmp/ab_mi.bak

corridas() {
    local tag=$1
    for i in $(seq 1 "$N"); do
        python -m core.cli --exp E07 --exec unifiednn \
            --enable-vectorized-fwd --enable-streams --enable-fused-loss \
            --seed 42 > "/tmp/ab_${tag}_$i.log" 2>&1
        printf "  %s %d: %s\n" "$tag" "$i" \
            "$(grep -oE 'T_group: [0-9.]+' "/tmp/ab_${tag}_$i.log" | tail -1)"
    done
}

echo "=== VIEJO (0faf5b0, con el bug) ==="
git checkout -q 0faf5b0
grep -q "running_mean.to(dt)" core/unifiednn.py && echo "  (bug confirmado en el codigo)" || echo "  OJO: no encuentro el bug, checkout mal"
corridas viejo

echo ""
echo "=== NUEVO (main, con los dos fixes) ==="
git checkout -q main
grep -q "save_invstd" core/unifiednn.py && echo "  (fix manual confirmado)" || echo "  OJO: no encuentro el fix"
corridas nuevo

echo ""
echo "=== RESULTADO ==="
python3 - <<'PY'
import re, glob, statistics as st
def leer(tag):
    v = []
    for f in sorted(glob.glob(f'/tmp/ab_{tag}_*.log')):
        m = re.search(r'T_group: ([0-9.]+)', open(f).read())
        if m:
            v.append(float(m.group(1)))
    return v
a, b = leer('viejo'), leer('nuevo')
if a and b:
    ma, mb = st.mean(a), st.mean(b)
    print(f"  viejo: {', '.join(f'{x:.1f}' for x in a)}  -> media {ma:.1f}s")
    print(f"  nuevo: {', '.join(f'{x:.1f}' for x in b)}  -> media {mb:.1f}s")
    print(f"  costo de los fixes: {(mb - ma) / ma * 100:+.1f}%")
    print()
    print("  referencia agosto (mismo codigo viejo, otro host): 76.0s")
    print(f"  este host vs agosto, con codigo viejo: {(ma - 76.0) / 76.0 * 100:+.1f}%")
PY

cp /tmp/ab_mg.bak runs/master_groups.csv
cp /tmp/ab_mi.bak runs/master_individual.csv
rm -rf runs/E07/2026081*
echo ""
echo "master restaurado"
