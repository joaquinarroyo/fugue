"""Prefetch de los datasets usados por los experimentos, para que ninguna
descarga caiga dentro de una medición.

Uso típico en una VM recién creada:

    python -m scripts.prefetch_datasets            # E01-E15 (campaña base)
    python -m scripts.prefetch_datasets --full     # + E16/E17 (ablación)

Los datasets van a ``./data/`` y se reusan vía ``Registries.get_dataset()``.

CIFAR y el mirror de Toronto
----------------------------
``cs.toronto.edu`` sirve los tarballs de CIFAR a ~110 kB/s **por conexión**, y
además corta transferencias a mitad de camino (visto: colgado en 108 de 170 MB).
Con 8 conexiones en paralelo el mismo servidor rinde ~430 kB/s, casi 4x. Por eso
los dos tarballs se bajan acá con ``aria2c`` antes de que torchvision los pida:
al encontrarlos en disco con el MD5 correcto, los da por buenos y no los
re-descarga. Si ``aria2c`` no está, se cae a ``curl`` con reintentos, que es
lento pero funciona.

El resto de las fuentes son rápidas y no necesitan tratamiento especial:
imagenette sale de S3 (fast.ai) y wikitext/sst2 del CDN de HuggingFace.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import time
from pathlib import Path

from helpers import paths
from helpers.registries import Registries

DATASETS_BASE = ["mnist", "cifar10", "cifar100", "cal_housing"]
DATASETS_E16_E17 = ["imagenette", "wikitext", "sst2"]
DATASETS_OPTIONAL = ["flowers102"]

# Tarballs servidos por cs.toronto.edu, con su MD5 oficial (el mismo que
# verifica torchvision).
CIFAR_TARBALLS = {
    "cifar-10-python.tar.gz": (
        "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
        "c58f30108f718f92721af3b95e74349a",
    ),
    "cifar-100-python.tar.gz": (
        "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
        "eb9058c3a382ffc7106e4002c42a8d85",
    ),
}


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_cifar_tarballs(root: Path) -> None:
    """Baja los tarballs de CIFAR en paralelo y verifica su MD5."""
    root.mkdir(parents=True, exist_ok=True)
    tiene_aria = shutil.which("aria2c") is not None
    if not tiene_aria:
        print("  (aria2c no está instalado: se usa curl, va a tardar bastante más)")

    for nombre, (url, md5_ok) in CIFAR_TARBALLS.items():
        destino = root / nombre
        if destino.exists() and _md5(destino) == md5_ok:
            print(f"  {nombre:<28} ya presente y verificado")
            continue

        print(f"  {nombre:<28} bajando... ", end="", flush=True)
        t0 = time.time()
        if tiene_aria:
            cmd = [
                "aria2c",
                "-x8",
                "-s8",
                "-q",
                "--allow-overwrite=true",
                "-d",
                str(root),
                "-o",
                nombre,
                url,
            ]
        else:
            cmd = ["curl", "-sSL", "--retry", "5", "-o", str(destino), url]
        subprocess.run(cmd, check=True)

        dt = time.time() - t0
        got = _md5(destino)
        tam = destino.stat().st_size / 1e6
        if got != md5_ok:
            raise RuntimeError(
                f"MD5 incorrecto para {nombre}: esperado {md5_ok}, obtenido {got}"
            )
        print(f"OK {tam:.0f} MB en {dt:.0f}s ({tam * 1e3 / dt:.0f} kB/s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Incluir los datasets de E16/E17 (imagenette, wikitext, sst2).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Incluir además los opcionales (flowers102).",
    )
    # Debe coincidir con lo que resuelven los loaders: si acá se usa un
    # './data' relativo al CWD y get_dataset resuelve $FUGUE_DATA_DIR, el
    # prefetch descarga a un lugar donde después nadie busca.
    parser.add_argument(
        "--root",
        default=str(paths.data_dir()),
        help="Directorio de datasets (default: $FUGUE_DATA_DIR o <repo>/data).",
    )
    args = parser.parse_args()

    root = Path(args.root)
    targets = list(DATASETS_BASE)
    if args.full:
        targets += DATASETS_E16_E17
    if args.all:
        targets += DATASETS_E16_E17 + DATASETS_OPTIONAL
    targets = list(dict.fromkeys(targets))

    print("Tarballs de CIFAR (mirror lento, descarga en paralelo)")
    print("-" * 60)
    _fetch_cifar_tarballs(root)

    print()
    print(f"Prefetch de {len(targets)} datasets en {root}/")
    print("-" * 60)
    for name in targets:
        t0 = time.time()
        print(f"  {name:<15} ", end="", flush=True)
        train, test, n_classes, in_shape = Registries.get_dataset(name, root=str(root))
        elapsed = time.time() - t0
        train_n = len(train) if hasattr(train, "__len__") else "?"
        test_n = len(test) if hasattr(test, "__len__") else "?"
        print(
            f"OK  train={train_n} test={test_n} classes={n_classes} "
            f"in_shape={in_shape}  ({elapsed:.1f}s)"
        )

    print("-" * 60)
    print(f"Listo. Datasets bajo {root}/")


if __name__ == "__main__":
    main()
