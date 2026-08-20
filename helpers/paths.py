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
    FUGUE_DATA_DIR      Where datasets are read from / downloaded to.
    FUGUE_RUNS_DIR      Where run artifacts and the master CSVs are written.
    FUGUE_REGISTRY_DIR  Where your own experiments and measured profiles live.
    FUGUE_OFFLINE       Truthy disables every dataset download.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR_ENV = "FUGUE_DATA_DIR"
RUNS_DIR_ENV = "FUGUE_RUNS_DIR"
REGISTRY_DIR_ENV = "FUGUE_REGISTRY_DIR"
FIGS_DIR_ENV = "FUGUE_FIGS_DIR"
OFFLINE_ENV = "FUGUE_OFFLINE"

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
    """Dataset storage root. Override with ``$FUGUE_DATA_DIR``."""
    return _from_env(DATA_DIR_ENV, REPO_ROOT / "data")


def runs_dir() -> Path:
    """Run artifacts + master CSV root. Override with ``$FUGUE_RUNS_DIR``."""
    return _from_env(RUNS_DIR_ENV, REPO_ROOT / "runs")


def figs_dir() -> Path:
    """Root for generated plots and tables. Override with ``$FUGUE_FIGS_DIR``.

    Each render still gets its own timestamped subdirectory underneath.  This
    used to be a bare ``Path("figs")``, so running the installed ``fugue plots``
    from a work directory scattered renders wherever the shell happened to be.
    """
    return _from_env(FIGS_DIR_ENV, REPO_ROOT / "figs")


def registry_dir() -> Path:
    """Where what *you* define and measure is stored, and nowhere else.

    Two files, both optional and both starting absent: ``experiments.json``
    with experiments of your own, and ``ram_profiles.json`` with what `fugue
    profile` measured on your GPUs. The catalogue that ships is code
    (:mod:`helpers.experiments`), so this directory holds only what the
    installation itself did not come with.

    It is a single home, not the first place to look: nothing searches
    elsewhere when a file is absent, it reads as empty and the writers create
    it. Point ``$FUGUE_REGISTRY_DIR`` at your own directory and the tool reads
    and writes there instead, starting from nothing — better than quietly
    mixing somebody else's measurements into your layout estimates.

    Inside a checkout that is ``<repo>/registry``, so a clone carries the
    profiles measured for it. Installed as a package it is
    ``$XDG_DATA_HOME/fugue`` (``~/.local/share/fugue``): writing your
    measurements next to the code in ``site-packages`` puts them where a
    reinstall wipes them and where two virtualenvs disagree about what you
    measured.
    """
    raw = os.environ.get(REGISTRY_DIR_ENV, "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    if (REPO_ROOT / "pyproject.toml").exists():
        return REPO_ROOT / "registry"
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    return (
        Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    ) / "fugue"


def offline() -> bool:
    """True when downloads are disabled via ``$FUGUE_OFFLINE``.

    Offline mode makes every dataset loader require the data to be present
    already, and fail loudly naming the expected location if it is not.
    """
    return os.environ.get(OFFLINE_ENV, "").strip().lower() in _TRUTHY


def downloads_enabled() -> bool:
    """Inverse of :func:`offline`, for readability at call sites."""
    return not offline()
