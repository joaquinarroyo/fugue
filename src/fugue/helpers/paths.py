"""Filesystem locations, overridable by environment variables.

WHY THIS EXISTS.  Bulk paths used to be written two different wrong ways.
``fugue/helpers/artifacts.py`` wrote to ``Path("runs")`` — relative to the *current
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


def _checkout_root() -> Path | None:
    """The repo root when running out of a source checkout, ``None`` if not.

    Once the package is pip-installed the code lives in ``site-packages``, and
    resolving data locations relative to ``__file__`` would write run artifacts
    and download datasets *inside the installed distribution* — recoverable
    only by reinstalling, and lost on upgrade.

    The test is deliberately on the **package's own** location and not on the
    working directory. Asking whether the cwd holds a ``pyproject.toml`` would
    say yes from the root of any Python project, and an installed fugue would
    then scatter ``runs/`` and ``data/`` through someone else's repo.
    """
    # src/fugue/helpers/paths.py -> helpers -> fugue -> src -> <repo>
    candidate = Path(__file__).resolve().parents[3]
    return candidate if (candidate / "pyproject.toml").is_file() else None


_CHECKOUT = _checkout_root()

DATA_DIR_ENV = "FUGUE_DATA_DIR"
RUNS_DIR_ENV = "FUGUE_RUNS_DIR"
REGISTRY_DIR_ENV = "FUGUE_REGISTRY_DIR"
EXPERIMENTS_DIR_ENV = "FUGUE_EXPERIMENTS_DIR"
PROFILES_DIR_ENV = "FUGUE_PROFILES_DIR"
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


#: Whether the code is running out of a checkout rather than an installed
#: distribution. A checkout keeps its data beside it — a clone carries its own
#: results and datasets — while an installation must not write next to the
#: code, where a reinstall wipes it and two virtualenvs disagree.
IN_CHECKOUT = _CHECKOUT is not None

#: The working directory as it was at import. Resolved once because Ray Tune
#: chdirs per trial: a default recomputed later would send one trial's results
#: somewhere else.
_CWD = Path.cwd().resolve()

#: The checkout when there is one, the working directory otherwise. Only read
#: through the functions below, which branch on ``IN_CHECKOUT`` first.
REPO_ROOT = _CHECKOUT or _CWD


def data_dir() -> Path:
    """Dataset storage root. Override with ``$FUGUE_DATA_DIR``.

    Installed, datasets go to ``$XDG_CACHE_HOME/fugue`` rather than beside the
    working directory: they are large, shared between projects, and re-fetching
    CIFAR because you ran the tool from a different folder is an hour nobody
    wants to spend twice.
    """
    if IN_CHECKOUT:
        return _from_env(DATA_DIR_ENV, REPO_ROOT / "data")
    return _from_env(DATA_DIR_ENV, _cache_home() / "data")


def runs_dir() -> Path:
    """Run artifacts + master CSV root. Override with ``$FUGUE_RUNS_DIR``.

    Installed, this is ``./runs`` in the directory you launched from: results
    belong to the work you are doing, so two projects keep two sets and
    ``fugue plots`` in the same directory finds what ``fugue run`` just wrote.
    """
    if IN_CHECKOUT:
        return _from_env(RUNS_DIR_ENV, REPO_ROOT / "runs")
    return _from_env(RUNS_DIR_ENV, _CWD / "runs")


def figs_dir() -> Path:
    """Root for generated plots and tables. Override with ``$FUGUE_FIGS_DIR``.

    Each render still gets its own timestamped subdirectory underneath. Beside
    the results it draws from, for the same reason.
    """
    if IN_CHECKOUT:
        return _from_env(FIGS_DIR_ENV, REPO_ROOT / "figs")
    return _from_env(FIGS_DIR_ENV, _CWD / "figs")


def _cache_home() -> Path:
    """``$XDG_CACHE_HOME/fugue``, or the conventional place."""
    raw = os.environ.get("XDG_CACHE_HOME", "").strip()
    return (Path(raw).expanduser() if raw else Path.home() / ".cache") / "fugue"


def registry_dir() -> Path:
    """Where what *you* define and measure is stored, and nowhere else.

    Two files, both optional and both starting absent: ``experiments.json``
    with experiments of your own, and ``ram_profiles.json`` with what `fugue
    profile` measured on your GPUs. The catalogue that ships is code
    (:mod:`fugue.helpers.experiments`), so this directory holds only what the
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
    if IN_CHECKOUT:
        return REPO_ROOT / "registry"
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    return (
        Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    ) / "fugue"


def experiments_dir() -> Path:
    """Where ``experiments.json`` lives. Override with ``$FUGUE_EXPERIMENTS_DIR``.

    Defaults to :func:`registry_dir`, which is where both files sat when there
    was one knob for the two. They are separable because they have opposite
    lives: experiments are what *you* write, profiles are what the machine
    measures on a particular card. Pointing the single knob at a directory of
    your own to define an experiment took the measured profiles with it, and
    every built-in experiment lost its concurrency estimate.

    Still one home and not a search path: what is not here does not exist.
    """
    return _from_env(EXPERIMENTS_DIR_ENV, registry_dir())


def profiles_dir() -> Path:
    """Where ``ram_profiles.json`` lives. Override with ``$FUGUE_PROFILES_DIR``.

    Defaults to :func:`registry_dir`. Set it to read measurements from a clone
    while writing experiments of your own somewhere else — the reverse of
    :func:`experiments_dir`, and the reason the two are separate.
    """
    return _from_env(PROFILES_DIR_ENV, registry_dir())


def offline() -> bool:
    """True when downloads are disabled via ``$FUGUE_OFFLINE``.

    Offline mode makes every dataset loader require the data to be present
    already, and fail loudly naming the expected location if it is not.
    """
    return os.environ.get(OFFLINE_ENV, "").strip().lower() in _TRUTHY


def downloads_enabled() -> bool:
    """Inverse of :func:`offline`, for readability at call sites."""
    return not offline()
