"""The experiments that ship with the tool.

Built in, the same way models and datasets are: a definition is data, and
keeping it in code means ``fugue run --exp demo-ensemble`` works from a plain
``pip install`` with nothing to copy into place. This used to be a JSON file
shipped as package data, which made the catalogue and the user's own
definitions the same file — so adding an experiment meant editing one inside
an installed package.

What a user adds lives apart, in ``$FUGUE_REGISTRY_DIR`` (see
:func:`helpers.paths.registry_dir`): their ``experiments.json`` is merged over
these, and a plugin can call :func:`register_experiment`. That directory starts
empty and only fills up with what they define or measure.

The ids are data keys: they are the ``exp_id`` column of every recorded run, so
renaming one orphans its results.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from fugue.helpers import paths

#: Examples, one per workload that needs no more than the built-in models and
#: datasets: small enough to run on any GPU in minutes, and a template to copy
#: into your own ``experiments.json``. Their ids say what they are rather than
#: number them: an id is any string, and it is the ``exp_id`` of every row the
#: experiment records.
BUILTIN: dict[str, dict[str, Any]] = {
    "demo-ensemble": {
        "type": "ensemble",
        "model": "resnet18",
        "dataset": "cifar10",
        "committee_size": 4,
        "batch_size": 128,
        "epochs": 2,
        "lr": 0.01,
        "optimizer": "sgd",
        "optimizer_kwargs": {"momentum": 0.9},
        "amp": True,
        "notes": "Four ResNet18 on CIFAR-10 with different seeds.",
    },
    "demo-cv": {
        "type": "cv",
        "model": "simplecnn",
        "dataset": "mnist",
        "folds": 3,
        "batch_size": 128,
        "epochs": 2,
        "lr": 0.001,
        "amp": True,
        "notes": "3-fold cross-validation of a small CNN on MNIST.",
    },
    "demo-hpo": {
        "type": "hpo",
        "model": "resnet18",
        "dataset": "cifar10",
        "search_space": {"lr": [0.001, 0.01], "batch_size": [64, 128], "epochs": [2]},
        "amp": True,
        "notes": "A 2x2 grid over learning rate and batch size.",
    },
}

#: Added at runtime by a plugin. Kept apart from BUILTIN so that what shipped
#: and what somebody added stay tellable apart in an error message.
_REGISTERED: dict[str, dict[str, Any]] = {}


def config_id(config: dict[str, Any]) -> str:
    """A short hash of what an experiment trains, recorded with each group.

    An id does not pin a definition: ``experiments.json`` can redefine one, and
    every ad-hoc run answers to the same default name whatever its flags say.

    Left out is what describes it without changing what it trains: its
    ``notes`` and the fields it asks to be copied to the group row
    (``record``).
    """
    trained = {k: v for k, v in config.items() if k not in ("notes", "record")}
    canonical = json.dumps(trained, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:10]


def recorded_fields(config: dict[str, Any]) -> dict[str, Any]:
    """The fields an experiment asks to be copied to its group row.

    An experiment's ``record`` maps column to value: labels the results are
    grouped by that the tool itself has no notion of, such as a size class.
    Each becomes a column of ``master_groups.csv`` for the runs of the
    experiments that declare it, blank in the others.
    """
    record = config.get("record") or {}
    if not isinstance(record, dict) or not all(isinstance(k, str) for k in record):
        raise ValueError(
            f"an experiment's 'record' must map column to value, got {record!r}"
        )
    # A label must not land on a column the tool fills itself: it would
    # overwrite the measurement (K, T_group) or put a column in the header
    # twice (a strategy's own, such as scheduler).
    from fugue.helpers.artifacts import reserved_group_columns

    if taken := sorted(set(record) & reserved_group_columns()):
        raise ValueError(
            f"an experiment's 'record' cannot name columns the tool writes: {taken}"
        )
    return dict(record)


def register_experiment(exp_id: str, config: dict[str, Any]) -> dict[str, Any]:
    """Define an experiment from a plugin, for this process.

    Rejects an id that is already taken: ``exp_id`` is what every recorded run
    is keyed by, so two definitions under one id make the results ambiguous.
    To deliberately replace a built-in, put it in your own ``experiments.json``
    — that path says so out loud when it overrides one.
    """
    if exp_id in BUILTIN or exp_id in _REGISTERED:
        raise ValueError(f"experiment {exp_id!r} is already defined")
    _REGISTERED[exp_id] = config
    # A catalogue already resolved (Registries.RUNS) gets it too, unless the
    # user's experiments.json redefines the id, which wins there.
    from fugue.helpers.registries import Registries

    resolved = Registries._resolved_runs()
    if resolved is not None:
        resolved.setdefault(exp_id, config)
    return config


def registered() -> dict[str, dict[str, Any]]:
    """Everything defined in code: what shipped, plus what plugins added."""
    return {**BUILTIN, **_REGISTERED}


def stored(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Experiments the user wrote, from their ``experiments.json``.

    Absent is the ordinary state — nobody has defined one yet — so it reads as
    empty rather than raising. There is no search: what is not in
    :func:`helpers.paths.experiments_dir` does not exist.
    """
    target = Path(path) if path else paths.experiments_dir() / "experiments.json"
    if not target.exists():
        return {}
    with target.open(encoding="utf-8") as fh:
        return json.load(fh)


def catalogue(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Every experiment in effect: what ships, what plugins added, then yours.

    In that order, so a definition of your own under an id that already exists
    wins. This is the one place the merge happens: the figures need it without
    importing the training stack, and :class:`helpers.registries.Registries`
    needs it with, and two spellings of "which experiments exist" would drift.
    """
    return {**registered(), **stored(path)}
