"""Tests for `fugue validate` — the pre-flight check over experiments.json.

The point of the command is to surface a typo before any GPU time is spent,
so these assert both that the shipped registry passes and that each class of
mistake is actually caught.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from fugue.core.cli import ExperimentRunner
from fugue.helpers.registries import DATASETS, MODELS, Registries


def _valid_ensemble() -> dict[str, Any]:
    return {
        "dataset": "cifar10",
        "model": "resnet18",
        "type": "ensemble",
        "committee_size": 3,
        "batch_size": 128,
        "epochs": 10,
        "lr": 0.01,
    }


def test_shipped_registry_validates() -> None:
    """The demos, and the test catalogue registered beside them, all resolve."""
    assert ExperimentRunner.validate_experiments() == 0


def test_hpo_hyperparameters_may_live_in_the_search_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """exp12-exp15 carry batch_size/epochs/lr inside search_space, not at top level.

    A validator that demanded them at the top level reported four false errors
    on a registry that runs fine.
    """
    monkeypatch.setattr(
        Registries,
        "_runs",
        {
            "X01": {
                "dataset": "cifar10",
                "model": "resnet18",
                "type": "hpo",
                "search_space": {"lr": [0.1], "batch_size": [64], "epochs": [5]},
            }
        },
    )
    assert ExperimentRunner.validate_experiments() == 0


def test_unknown_model_is_an_error(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    cfg = _valid_ensemble() | {"model": "resnet9999"}
    monkeypatch.setattr(Registries, "_runs", {"X01": cfg}, raising=False)
    assert ExperimentRunner.validate_experiments() == 1
    assert "resnet9999" in capsys.readouterr().out


def test_unknown_dataset_is_an_error(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    cfg = _valid_ensemble() | {"dataset": "not_a_dataset"}
    monkeypatch.setattr(Registries, "_runs", {"X01": cfg}, raising=False)
    assert ExperimentRunner.validate_experiments() == 1
    assert "not_a_dataset" in capsys.readouterr().out


def test_unknown_type_is_an_error(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    cfg = _valid_ensemble() | {"type": "teleportation"}
    monkeypatch.setattr(Registries, "_runs", {"X01": cfg}, raising=False)
    assert ExperimentRunner.validate_experiments() == 1
    assert "teleportation" in capsys.readouterr().out


def test_missing_training_keys_are_reported_together(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    cfg = _valid_ensemble()
    del cfg["epochs"]
    del cfg["lr"]
    monkeypatch.setattr(Registries, "_runs", {"X01": cfg}, raising=False)
    assert ExperimentRunner.validate_experiments() == 1
    out = capsys.readouterr().out
    assert "epochs" in out and "lr" in out


def test_ensemble_without_committee_size_is_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    cfg = _valid_ensemble()
    del cfg["committee_size"]
    monkeypatch.setattr(Registries, "_runs", {"X01": cfg}, raising=False)
    assert ExperimentRunner.validate_experiments() == 1
    assert "committee_size" in capsys.readouterr().out


def test_cv_without_folds_is_an_error(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    cfg = _valid_ensemble() | {"type": "cv"}
    del cfg["committee_size"]
    monkeypatch.setattr(Registries, "_runs", {"X01": cfg}, raising=False)
    assert ExperimentRunner.validate_experiments() == 1
    assert "folds" in capsys.readouterr().out


def test_multi_model_entry_missing_a_key_is_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    cfg = {
        "type": "multi_model",
        "models": [
            {
                "name": "resnet18",
                "dataset": "cifar10",
                "batch_size": 64,
                "epochs": 1,
                "lr": 0.1,
            },
            {"name": "simplecnn", "dataset": "mnist", "batch_size": 64},  # no epochs/lr
        ],
    }
    monkeypatch.setattr(Registries, "_runs", {"X01": cfg}, raising=False)
    assert ExperimentRunner.validate_experiments() == 1
    out = capsys.readouterr().out
    assert "models[1]" in out


def test_a_multi_model_priority_is_an_error_not_ignored(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """Accepted and ignored until nothing read it: now it says so."""
    entry = {"name": "resnet18", "dataset": "cifar10", "batch_size": 64}
    cfg = {
        "type": "multi_model",
        "epochs": 1,
        "lr": 0.1,
        "models": [{**entry, "epochs": 1, "lr": 0.1, "priority": 1}],
    }
    monkeypatch.setattr(Registries, "_runs", {"X01": cfg}, raising=False)
    assert ExperimentRunner.validate_experiments() == 1
    assert "'priority', which nothing reads" in capsys.readouterr().out


def test_missing_profile_is_a_warning_not_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """An unprofiled pair blocks that experiment but is not a registry defect —
    it is fixed by running the profiler, so it must not fail the whole check."""
    cfg = _valid_ensemble() | {"model": "resnet50", "dataset": "cifar100"}
    monkeypatch.setattr(Registries, "_runs", {"X01": cfg}, raising=False)
    # Patch on Registries, NOT on type(Registries): the metaclass property does
    # `cls._profiles = ...` with cls=Registries, so after the first read the
    # class carries its own attribute and it shadows the metaclass one forever.
    # Patching the metaclass here silently did nothing, and the assertion below
    # passed only because this host's bucket happens to lack the key.
    monkeypatch.setattr(
        Registries, "_profiles", {"resnet18__cifar10": {"vram_mb": 1.0}}, raising=False
    )
    assert ExperimentRunner.validate_experiments() == 0
    assert "no RAM/VRAM profile" in capsys.readouterr().out


# ── The factories behind the names ───────────────────────────────────────────


def _one_argument(n_classes: int) -> None:
    raise AssertionError("validate must not build a model")


def _loader(root: Any, download: bool) -> None:
    raise AssertionError("validate must not load a dataset")


@pytest.fixture
def broken_plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """One factory for each way a plugin's can be wrong, one experiment each."""
    (tmp_path / "plugin_missing_dep.py").write_text("import not_installed_anywhere\n")
    monkeypatch.syspath_prepend(tmp_path)
    models = {
        "typo": "fugue.helpers.models:build_resnet81",
        "no_import": "plugin_missing_dep:build",
        "one_arg": _one_argument,
        "a_string": "fugue.helpers.registry:PLUGINS_ENV",
    }
    for name, target in models.items():
        MODELS.register(name, target)  # type: ignore[arg-type]
    DATASETS.register("bad_loader", _one_argument)  # type: ignore[arg-type]
    DATASETS.register("good_loader", _loader)  # type: ignore[arg-type]
    runs = {f"X_{m}": _valid_ensemble() | {"model": m} for m in models}
    runs["X_again"] = _valid_ensemble() | {"model": "one_arg"}
    runs["X_data"] = _valid_ensemble() | {"dataset": "bad_loader"}
    runs["X_ok"] = _valid_ensemble() | {"dataset": "good_loader"}
    monkeypatch.setattr(Registries, "_runs", runs)
    yield
    for name in models:
        MODELS.unregister(name)
    for name in ("bad_loader", "good_loader"):
        DATASETS.unregister(name)


def test_every_factory_that_would_fail_at_run_time_is_reported(
    broken_plugin: None, capsys
) -> None:
    """Registered, so the name check passes; each would only have failed when
    the first job asked for it. All are reported in one go, nothing is called,
    and one shared by several experiments is reported once, naming them."""
    assert ExperimentRunner.validate_experiments() == 1
    errors = [
        line.split("❌ ")[1]
        for line in capsys.readouterr().out.splitlines()
        if "❌" in line
    ]
    assert len(errors) == 5, errors
    typo, no_import, one_arg, a_string, data = errors
    assert typo.startswith("X_typo: model 'typo' does not import")
    assert "fugue.helpers.models:build_resnet81" in typo
    assert no_import.startswith("X_no_import: model 'no_import' does not import")
    assert "not_installed_anywhere" in no_import
    assert one_arg.startswith("X_one_arg, X_again: model 'one_arg' must accept")
    assert "(n_classes, in_shape)" in one_arg
    assert a_string.startswith("X_a_string: model 'a_string' is not callable")
    assert data.startswith("X_data: dataset 'bad_loader' must accept (root, download)")
