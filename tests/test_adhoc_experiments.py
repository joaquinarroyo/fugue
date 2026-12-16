"""Running something the registry never heard of.

``experiments.json`` was the only way to say what to train, so trying one model
on one dataset meant editing a file that is otherwise a record of the campaign.
These flags build the same shape of definition in memory instead — and the
matrix path has to be able to hand that definition to its child processes,
which is what the round-trip test covers.
"""

from __future__ import annotations

import pytest

from fugue.core.cli import define_adhoc_experiment
from fugue.core.options import RunOptions
from fugue.core.parser import build_parser
from fugue.core.workloads import parse_search_space
from fugue.helpers.registries import Registries


@pytest.fixture
def scratch_runs():
    saved = dict(Registries.RUNS)
    yield
    Registries.RUNS.clear()
    Registries.RUNS.update(saved)


def _args(*argv: str):
    return build_parser().parse_args(argv)


def test_ensemble_definition_has_the_registry_shape(scratch_runs) -> None:
    exp = define_adhoc_experiment(
        _args("--model", "mlp", "--dataset", "cal_housing", "--k", "4", "--epochs", "2")
    )
    cfg = Registries.RUNS[exp]
    assert exp == "adhoc"
    assert cfg == {
        "type": "ensemble",
        "model": "mlp",
        "dataset": "cal_housing",
        "batch_size": 128,
        "epochs": 2,
        "lr": 0.01,
        "optimizer": "adamw",
        "task": "classification",
        "committee_size": 4,
    }


def test_the_task_reaches_the_definition(scratch_runs) -> None:
    """Without this the loss is picked by default: a regression run trained
    against cross-entropy, which fails on the target dtype if you are lucky."""
    exp = define_adhoc_experiment(
        _args("--model", "mlp", "--dataset", "cal_housing", "--task", "regression")
    )
    assert Registries.RUNS[exp]["task"] == "regression"


def test_cv_uses_folds(scratch_runs) -> None:
    exp = define_adhoc_experiment(
        _args("--model", "mlp", "--dataset", "cal_housing", "--type", "cv", "--k", "5")
    )
    assert Registries.RUNS[exp]["folds"] == 5


def test_hpo_needs_a_search_space(scratch_runs) -> None:
    with pytest.raises(SystemExit, match="--search-space"):
        define_adhoc_experiment(
            _args("--model", "mlp", "--dataset", "cal_housing", "--type", "hpo")
        )


def test_hpo_space_is_parsed_and_typed(scratch_runs) -> None:
    exp = define_adhoc_experiment(
        _args(
            "--model",
            "mlp",
            "--dataset",
            "cal_housing",
            "--type",
            "hpo",
            "--search-space",
            "lr=0.1,0.01",
            "batch_size=64,128",
        )
    )
    assert Registries.RUNS[exp]["search_space"] == {
        "lr": [0.1, 0.01],
        "batch_size": [64, 128],
    }


def test_search_space_rejects_junk() -> None:
    with pytest.raises(SystemExit, match="KEY=V1,V2"):
        parse_search_space(["lr"])


def test_multi_model_pairs_models_with_datasets(scratch_runs) -> None:
    exp = define_adhoc_experiment(
        _args(
            "--type",
            "multi_model",
            "--model",
            "mlp",
            "simplecnn",
            "--dataset",
            "cal_housing",
            "cifar10",
        )
    )
    entries = Registries.RUNS[exp]["models"]
    assert [(e["name"], e["dataset"]) for e in entries] == [
        ("mlp", "cal_housing"),
        ("simplecnn", "cifar10"),
    ]


def test_multi_model_refuses_a_mismatched_pairing(scratch_runs) -> None:
    with pytest.raises(SystemExit, match="pairs each --model"):
        define_adhoc_experiment(
            _args("--type", "multi_model", "--model", "mlp", "--dataset", "a", "b")
        )


def test_single_model_types_refuse_a_list(scratch_runs) -> None:
    with pytest.raises(SystemExit, match="takes one --model"):
        define_adhoc_experiment(
            _args("--model", "mlp", "simplecnn", "--dataset", "cal_housing")
        )


def test_a_name_already_in_the_registry_is_refused(scratch_runs) -> None:
    with pytest.raises(SystemExit, match="already defined"):
        define_adhoc_experiment(
            _args("--model", "mlp", "--dataset", "cal_housing", "--name", "E01")
        )


def test_the_definition_survives_the_trip_to_a_child_process(scratch_runs) -> None:
    """A matrix spawns one process per cell, so the child rebuilds the ad-hoc
    experiment from the forwarded flags. If they do not round-trip, the child
    runs something else than the parent described."""
    parent = _args(
        "--model",
        "mlp",
        "--dataset",
        "cal_housing",
        "--type",
        "hpo",
        "--search-space",
        "lr=0.1,0.01",
        "--name",
        "sweep",
        "--epochs",
        "3",
    )
    define_adhoc_experiment(parent)
    original = dict(Registries.RUNS["sweep"])

    del Registries.RUNS["sweep"]
    child = _args(*RunOptions.from_args(parent, exp="sweep", executor="seq").argv())
    define_adhoc_experiment(child)

    assert Registries.RUNS["sweep"] == original
