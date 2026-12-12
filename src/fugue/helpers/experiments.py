"""The experiments that ship with the tool.

Built in, the same way models and datasets are: a definition is data, and
keeping it in code means ``fugue run --exp E01`` works from a plain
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

#: The experiments this project was built around: E01-E11 compare executors on
#: ensembles and cross-validation, E12-E15 sweep hyperparameters, and E16-E17
#: reproduce the two heterogeneous multi-model groups of Taki et al. 2024.
BUILTIN: dict[str, dict[str, Any]] = {
    "E01": {
        "dataset": "cifar10",
        "model": "resnet18",
        "type": "ensemble",
        "size": "medium",
        "committee_size": 3,
        "batch_size": 128,
        "epochs": 10,
        "lr": 0.01,
        "optimizer": "sgd",
        "optimizer_kwargs": {"momentum": 0.9},
        "amp": True,
        "notes": "Liviano, committee chico",
    },
    "E02": {
        "dataset": "cifar10",
        "model": "resnet18",
        "type": "ensemble",
        "size": "medium",
        "committee_size": 7,
        "batch_size": 128,
        "epochs": 10,
        "lr": 0.01,
        "optimizer": "sgd",
        "optimizer_kwargs": {"momentum": 0.9},
        "amp": True,
        "notes": "Liviano, committee grande",
    },
    "E03": {
        "dataset": "cifar100",
        "model": "resnet50",
        "type": "ensemble",
        "size": "large",
        "committee_size": 2,
        "batch_size": 64,
        "epochs": 15,
        "lr": 0.01,
        "optimizer": "sgd",
        "optimizer_kwargs": {"momentum": 0.9},
        "amp": True,
        "notes": "Medio, VRAM tight con N=2",
    },
    "E04": {
        "dataset": "cifar100",
        "model": "resnet50",
        "type": "ensemble",
        "size": "large",
        "committee_size": 5,
        "batch_size": 64,
        "epochs": 15,
        "lr": 0.01,
        "optimizer": "sgd",
        "optimizer_kwargs": {"momentum": 0.9},
        "amp": True,
        "notes": "Medio, saturacion VRAM con N=5",
    },
    "E05": {
        "dataset": "cal_housing",
        "model": "mlp",
        "type": "ensemble",
        "size": "small",
        "committee_size": 5,
        "batch_size": 256,
        "epochs": 20,
        "lr": 0.001,
        "optimizer": "adam",
        "task": "regression",
        "amp": False,
        "notes": "Minimo, overhead scheduling",
    },
    "E06": {
        "dataset": "cal_housing",
        "model": "mlp",
        "type": "ensemble",
        "size": "small",
        "committee_size": 15,
        "batch_size": 256,
        "epochs": 20,
        "lr": 0.001,
        "optimizer": "adam",
        "task": "regression",
        "amp": False,
        "notes": "Minimo, concurrencias extremas",
    },
    "E07": {
        "dataset": "cifar10",
        "model": "mobilenet_v3_small",
        "type": "cv",
        "size": "small",
        "folds": 3,
        "batch_size": 256,
        "epochs": 5,
        "lr": 0.001,
        "amp": True,
        "notes": "Lightweight, fast cross-validation, highly parallelizable",
    },
    "E08": {
        "dataset": "cifar100",
        "model": "resnet18",
        "type": "cv",
        "size": "medium",
        "folds": 3,
        "batch_size": 128,
        "epochs": 5,
        "lr": 0.001,
        "amp": True,
        "notes": "More realistic CV (more classes)",
    },
    "E09": {
        "dataset": "cifar100",
        "model": "mobilenet_v3_small",
        "type": "cv",
        "size": "small",
        "folds": 5,
        "batch_size": 64,
        "epochs": 8,
        "lr": 0.001,
        "amp": True,
        "notes": "5-fold CV: lightweight model (2.5M) + bs=64 to saturate GPU, "
        "folds independent",
    },
    "E10": {
        "dataset": "cifar10",
        "model": "resnet18",
        "type": "cv",
        "size": "medium",
        "folds": 5,
        "batch_size": 32,
        "epochs": 8,
        "lr": 0.001,
        "amp": True,
        "notes": "5-fold CV: ResNet18 + bs=32 → GPU util ~25%, folds independent",
    },
    "E11": {
        "dataset": "cifar100",
        "model": "resnet50",
        "type": "cv",
        "size": "large",
        "folds": 5,
        "batch_size": 16,
        "epochs": 5,
        "lr": 0.001,
        "amp": True,
        "notes": "5-fold CV: large model but bs=16 → reduces per-job "
        "utilization, 5 folds fit in 15GB",
    },
    "E12": {
        "dataset": "cifar10",
        "model": "resnet18",
        "type": "hpo",
        "size": "medium",
        "search_space": {
            "lr": [0.0001, 0.0003, 0.001],
            "batch_size": [64, 128],
            "epochs": [5],
        },
        "amp": True,
        "notes": "Pipeline-bound HPO, medium ResNet18 (6 trials = 3x2x1)",
    },
    "E13": {
        "dataset": "cifar10",
        "model": "resnet50",
        "type": "hpo",
        "size": "large",
        "search_space": {
            "lr": [0.0001, 0.0003, 0.001],
            "batch_size": [32, 64],
            "epochs": [5],
        },
        "amp": True,
        "notes": "Heavy HPO, ResNet50 + small batch to stress GPU (6 trials = 3x2x1)",
    },
    "E14": {
        "dataset": "cifar10",
        "model": "simplecnn",
        "type": "hpo",
        "size": "small",
        "search_space": {
            "lr": [0.0001, 0.0005, 0.001, 0.003],
            "batch_size": [32, 64],
            "epochs": [10],
        },
        "amp": True,
        "notes": "HPO minimal SimpleCNN model, many cheap trials (8 trials = 4x2x1)",
    },
    "E15": {
        "dataset": "cifar100",
        "model": "mobilenet_v3_small",
        "type": "hpo",
        "size": "small",
        "search_space": {
            "lr": [0.0001, 0.0003, 0.001],
            "batch_size": [32, 64, 128],
            "epochs": [10],
        },
        "amp": True,
        "notes": "HPO lightweight MobileNet + long epochs, amortizes overhead "
        "(9 trials = 3x3x1)",
    },
    "E16": {
        "type": "multi_model",
        "size": "mixed",
        "scheduler": "priority",
        "models": [
            {
                "name": "lenet",
                "dataset": "mnist",
                "batch_size": 256,
                "epochs": 20,
                "lr": 0.01,
                "optimizer": "sgd",
                "optimizer_kwargs": {"momentum": 0.9},
                "priority": 1,
            },
            {
                "name": "resnet18",
                "dataset": "cifar10",
                "batch_size": 128,
                "epochs": 100,
                "lr": 0.001,
                "optimizer": "sgd",
                "optimizer_kwargs": {"momentum": 0.9},
                "priority": 2,
            },
            {
                "name": "resnet50",
                "dataset": "cifar100",
                "batch_size": 64,
                "epochs": 120,
                "lr": 0.002,
                "optimizer": "sgd",
                "optimizer_kwargs": {"momentum": 0.9},
                "priority": 3,
            },
        ],
        "amp": True,
        "notes": "Group A of the UnifiedNN paper (Taki et al. 2024). "
        "Heterogeneous multi-model workload: LeNet/MNIST (20 ep) + "
        "ResNet18/CIFAR-10 (100 ep) + ResNet50/CIFAR-100 (120 ep). "
        "The paper's exact hyperparameters (Table 2). Needs a GPU with "
        ">= 16GB; an A100 for wall-clock comparable to the paper.",
    },
    "E17": {
        "type": "multi_model",
        "size": "mixed",
        "scheduler": "priority",
        "models": [
            {
                "name": "transformer",
                "dataset": "wikitext",
                "batch_size": 10,
                "epochs": 10,
                "lr": 5.0,
                # Plain SGD, as in the paper's Table 2. Momentum 0.9 on top of
                # lr 5.0 multiplied the effective step by ten and the model
                # diverged in every configuration (loss 115, accuracy 0).
                "optimizer": "sgd",
                "optimizer_kwargs": {},
                # The recipe lr 5.0 comes from (PyTorch's word language model)
                # clips the gradient norm at 0.5; without it SGD diverges to
                # NaN whatever the initialisation, and AMP's scaler then skips
                # every step, freezing the weights.
                "grad_clip": 0.5,
                "task": "language_modeling",
                "priority": 1,
            },
            {
                "name": "xlm_roberta",
                "dataset": "sst2",
                "batch_size": 16,
                "epochs": 5,
                "lr": 1e-05,
                "optimizer": "adam",
                "optimizer_kwargs": {},
                "task": "classification",
                "priority": 1,
            },
            {
                "name": "vgg16_cbam",
                "dataset": "imagenette",
                "batch_size": 64,
                "epochs": 10,
                "lr": 0.002,
                "optimizer": "sgd",
                "optimizer_kwargs": {"momentum": 0.9},
                "task": "classification",
                "priority": 2,
            },
        ],
        "amp": True,
        "notes": "Group B of the UnifiedNN paper. Heavy heterogeneous "
        "NLP+CV workload: Transformer/WikiText + XLM-RoBERTa/SST-2 + "
        "VGG16+CBAM/Imagenette. The paper's hyperparameters (Table 2). "
        "REQUIRES a GPU with >= 24 GB VRAM (XLM-RoBERTa is ~278M params). "
        "NOT feasible on a T4. The VRAM/RAM profiles in ram_profiles.json "
        "are PLACEHOLDERS: re-profile on an A100 before running E17.",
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
    ``notes`` and ``size``, and the ``priority`` of each entry of ``models``.
    Only there: a search space may well have a ``size`` of its own.
    """
    trained = {k: v for k, v in config.items() if k not in ("notes", "size")}
    if isinstance(models := trained.get("models"), (list, tuple)):
        trained["models"] = [
            {k: v for k, v in entry.items() if k != "priority"}
            if isinstance(entry, dict)
            else entry
            for entry in models
        ]
    canonical = json.dumps(trained, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:10]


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
