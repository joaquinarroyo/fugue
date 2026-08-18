"""Filesystem locations, overridable by environment variables.

WHY THIS EXISTS.  Bulk paths used to be written two different wrong ways.
``helpers/artifacts.py`` wrote to ``Path("runs")`` — relative to the *current
working directory*, so results landed wherever the process happened to start,
and a Ray Tune trial (which chdirs into a per-trial directory) would scatter
them.  Datasets, meanwhile, were pinned to ``<repo>/data`` with no way to point
at a copy that was already on disk.

Everything that reads bulk data or writes results resolves through here, so a
fresh clone can be aimed at existing datasets and a scratch results directory
without editing any code.

Environment variables:
    TESINA_DATA_DIR   Where datasets are read from / downloaded to.
    TESINA_RUNS_DIR   Where run artifacts and the master CSVs are written.
    TESINA_OFFLINE    Truthy disables every dataset download.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR_ENV = "TESINA_DATA_DIR"
RUNS_DIR_ENV = "TESINA_RUNS_DIR"
OFFLINE_ENV = "TESINA_OFFLINE"

_TRUTHY = {"1", "true", "yes", "on"}


def _from_env(var: str, default: Path) -> Path:
    """Resolve ``var`` to an ABSOLUTE path, falling back to ``default``.

    Absolute matters: Ray Tune chdirs per trial, so a relative root would make
    each trial miss the cache and re-download the dataset.
    """
    raw = os.environ.get(var, "").strip()
    if not raw:
        return default
    return Path(raw).expanduser().resolve()


def data_dir() -> Path:
    """Dataset storage root. Override with ``$TESINA_DATA_DIR``."""
    return _from_env(DATA_DIR_ENV, REPO_ROOT / "data")


def runs_dir() -> Path:
    """Run artifacts + master CSV root. Override with ``$TESINA_RUNS_DIR``."""
    return _from_env(RUNS_DIR_ENV, REPO_ROOT / "runs")


def registry_dir() -> Path:
    """Directory holding ``experiments.json`` and ``ram_profiles.json``."""
    return REPO_ROOT / "registry"


def offline() -> bool:
    """True when downloads are disabled via ``$TESINA_OFFLINE``.

    Offline mode makes every dataset loader require the data to be present
    already, and fail loudly naming the expected location if it is not.
    """
    return os.environ.get(OFFLINE_ENV, "").strip().lower() in _TRUTHY


def downloads_enabled() -> bool:
    """Inverse of :func:`offline`, for readability at call sites."""
    return not offline()
