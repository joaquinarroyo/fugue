#!/usr/bin/env python3
"""Copy a generated figure set into the thesis, wholesale.

WHY THIS EXISTS. ``figs/gen_all_plots.py`` writes to a timestamped directory;
the document reads images from ``thesis/src/img/figs`` and ``\\input``s the
generated tables from ``thesis/src/src``. Until this script the bridge was
manual copying, which is how the thesis ended up carrying figures generated
before the data fixes of August 2026 while the text already quoted the
corrected numbers.

Everything in the set is copied, preserving the subdirectory layout, rather
than a curated list: a mapping has to be kept in step with the generator, and
a new figure missing from it would silently never reach the document. Images
keep their generated path, so ``base_nocompile/speedup.png`` is included as
``img/figs/base_nocompile/speedup.png``.

Run it after ``python -m figs.gen_all_plots``; with no argument it takes the
newest set under ``figs/``.

Los renders no se versionan (ver `.gitignore`): son derivados de los CSV
maestros. El flujo es regenerar y sincronizar — lo que queda en git son las
copias bajo ``thesis/src/img/``, que es lo que compila la tesis.

Usage:
    fugue-plots                                  # genera un render nuevo
    python scripts/sync_thesis_figs.py           # sincroniza el más reciente
    python scripts/sync_thesis_figs.py figs/<timestamp> --dry-run
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

IMG_DEST = Path("thesis/src/img/figs")
TEX_DEST = Path("thesis/src/src")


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
    if not src.is_dir():
        raise SystemExit(f"{src} is not a directory")
    print(f"desde {src}\n")
    dry = "(dry) " if args.dry_run else ""

    # Images: wipe first, so a figure dropped from the generator also
    # disappears from the thesis instead of lingering as a stale include.
    if IMG_DEST.exists() and not args.dry_run:
        shutil.rmtree(IMG_DEST)
    imgs = sorted(src.rglob("*.png"))
    for path in imgs:
        rel = path.relative_to(src)
        dst = IMG_DEST / rel
        if not args.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst)
        print(f"  {dry}img  {rel}")

    # Generated tables are \input from src/, next to the hand-written chapters.
    tables = sorted(src.glob("table_*.tex"))
    for path in tables:
        if not args.dry_run:
            shutil.copy2(path, TEX_DEST / path.name)
        print(f"  {dry}tex  {path.name}")

    print(f"\nimágenes: {len(imgs)} | tablas: {len(tables)}")
    if args.dry_run:
        print("(dry-run: no se escribió nada)")
        return 0

    # The document has to reference what was copied; anything it includes and
    # the set does not provide would only fail at compile time.
    incluidas = set()
    for tex in TEX_DEST.glob("*.tex"):
        for line in tex.read_text().splitlines():
            if "includegraphics" in line and "img/figs/" in line:
                incluidas.add(line.split("img/figs/")[1].split("}")[0])
    presentes = {str(p.relative_to(src)) for p in imgs}
    rotas = sorted(incluidas - presentes)
    sueltas = sorted(presentes - incluidas)
    if rotas:
        print(f"REFERENCIAS ROTAS: {', '.join(rotas)}")
    print(f"generadas y no referenciadas: {len(sueltas)}")
    return 1 if rotas else 0


if __name__ == "__main__":
    raise SystemExit(main())
