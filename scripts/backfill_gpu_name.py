#!/usr/bin/env python3
"""Rellena la columna ``gpu_name`` en los CSV maestros leyendo los artefactos.

POR QUÉ EXISTE. El nombre de la GPU se guardaba únicamente dentro de la clave
``env`` de cada ``group_summary.json``; los CSV maestros no lo tenían. Sin esa
columna no había forma de separar las campañas de T4 de las de L4, y
``figs.plotter.filter_by_gpu`` --que es lo que usa ``--gpu``-- encontraba la
columna ausente y devolvía el DataFrame entero sin avisar: los gráficos
promediaban las dos GPU en el mismo número.

``helpers/artifacts.py`` ya escribe la columna para las corridas nuevas. Este
script la reconstruye para las viejas, una sola vez.

Uso:
    python scripts/backfill_gpu_name.py --dry-run   # muestra qué haría
    python scripts/backfill_gpu_name.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

RUNS = Path("runs")


def gpu_por_grupo() -> dict[str, str]:
    """Mapa group_id -> gpu_name, leído del ``env`` de cada group_summary.json."""
    mapa: dict[str, str] = {}
    for f in RUNS.glob("E*/*/group_summary.json"):
        try:
            d = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        gpu = (d.get("env") or {}).get("gpu_name")
        if d.get("group_id") and gpu:
            mapa[str(d["group_id"])] = str(gpu)
    return mapa


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    mapa = gpu_por_grupo()
    print(f"group_summary.json con gpu_name: {len(mapa)}")

    for nombre in ("master_groups.csv", "master_individual.csv"):
        path = RUNS / nombre
        df = pd.read_csv(path)
        gpu = df["group_id"].map(mapa)
        faltan = int(gpu.isna().sum())
        print(f"\n{nombre}: {len(df)} filas | sin gpu_name: {faltan}")
        if faltan:
            sin = sorted(df.loc[gpu.isna(), "group_id"].unique())[:5]
            print(f"  grupos sin artefacto: {sin}")
        print(f"  reparto: {gpu.value_counts().to_dict()}")

        if not args.dry_run:
            df["gpu_name"] = gpu.fillna("")
            df.to_csv(path, index=False)
            print(f"  escrito {path}")

    if args.dry_run:
        print("\n(dry-run: no se escribió nada)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
