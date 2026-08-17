#!/usr/bin/env python3
"""Copy a generated figure set into the thesis image directory.

WHY THIS EXISTS. ``figs/gen_all_plots.py`` writes to a timestamped directory
with names that describe the comparison (``base_nocompile/speedup.png``), while
the document includes flat names (``img/figs/base_nc_speedup.png``). Until now
the bridge was manual copying, which is how the thesis ended up carrying
figures generated before the data fixes of August 2026 while the text quoted
the corrected numbers.

Run it after ``python -m figs.gen_all_plots``; with no argument it picks the
newest directory under ``figs/``.

Usage:
    python scripts/sync_thesis_figs.py
    python scripts/sync_thesis_figs.py figs/2026-08-17_14-57-22 --dry-run
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

DEST = Path("thesis/doc/img/figs")

# source path inside the generated set -> name the document includes
MAPPING = {
    "base_nocompile/speedup.png": "base_nc_speedup.png",
    "base_nocompile/throughput.png": "base_nc_throughput.png",
    "base_nocompile/wallclock.png": "base_nc_wallclock.png",
    "base_nocompile/energy.png": "base_nc_energy.png",
    "base_nocompile/energy_efficiency.png": "base_nc_energy_eff.png",
    "base_nocompile/gpu_util.png": "base_nc_gpu_util.png",
    "base_nocompile/scatter_util_vs_time.png": "base_nc_scatter.png",
    "base_compile/speedup.png": "base_c_speedup.png",
    "base_compile/energy_efficiency.png": "base_c_energy_eff.png",
    "hpo_nocompile/speedup.png": "hpo_nc_speedup.png",
    "hpo_nocompile/energy_efficiency.png": "hpo_nc_energy_eff.png",
    "ablation/ablation_speedup.png": "ablation_speedup.png",
    "ablation/ablation_throughput.png": "ablation_throughput.png",
    "quality_accuracy.png": "quality_accuracy.png",
    "quality_loss.png": "quality_loss.png",
}


def newest_set() -> Path:
    dirs = sorted(p for p in Path("figs").glob("2026-*") if p.is_dir())
    if not dirs:
        raise SystemExit("no generated figure set under figs/")
    return dirs[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", nargs="?", help="generated set (default: newest)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = Path(args.source) if args.source else newest_set()
    print(f"desde {src}\nhacia {DEST}\n")
    DEST.mkdir(parents=True, exist_ok=True)

    copiadas = faltantes = 0
    for rel, name in MAPPING.items():
        origen = src / rel
        if not origen.exists():
            print(f"  FALTA  {rel}")
            faltantes += 1
            continue
        if not args.dry_run:
            shutil.copy2(origen, DEST / name)
        print(f"  {'(dry) ' if args.dry_run else ''}{rel:44s} -> {name}")
        copiadas += 1

    huerfanas = sorted(
        p.name for p in DEST.glob("*.png") if p.name not in MAPPING.values()
    )
    print(f"\ncopiadas: {copiadas} | ausentes en el origen: {faltantes}")
    if huerfanas:
        print(f"en destino y fuera del mapeo: {', '.join(huerfanas)}")
    return 1 if faltantes else 0


if __name__ == "__main__":
    raise SystemExit(main())
