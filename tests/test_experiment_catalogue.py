"""Where experiments come from, now that the catalogue ships as code.

The experiments that ship used to be a JSON file inside the ``registry``
package, which made the tool's catalogue and the user's own definitions the
same file: adding an experiment meant editing one inside an installed
distribution, and a ``pip install`` that missed the package data had no
experiments at all.

They are built in now, like models and datasets — a few demos, the campaign's
own living in the thesis repository as a plugin — and ``registry/`` holds only
what somebody defines or measures for themselves, starting empty.
"""

from __future__ import annotations

import json

import pytest

from fugue.helpers import paths
from fugue.helpers.experiments import (
    _REGISTERED,
    BUILTIN,
    catalogue,
    register_experiment,
    registered,
    stored,
)
from fugue.helpers.registries import Registries


@pytest.fixture(autouse=True)
def fresh_catalogue():
    """Nothing here may leak into another test's registry."""
    before = dict(_REGISTERED)
    Registries.reset_runs_cache()
    yield
    _REGISTERED.clear()
    _REGISTERED.update(before)
    Registries.reset_runs_cache()


# ── What ships ───────────────────────────────────────────────────────────────


def test_the_demo_experiments_ship_with_the_tool() -> None:
    """One per workload the built-in models and datasets can run, under ids
    that say what they are."""
    assert list(BUILTIN) == ["demo-ensemble", "demo-cv", "demo-hpo"]
    assert [cfg["type"] for cfg in BUILTIN.values()] == ["ensemble", "cv", "hpo"]


def test_the_demo_experiments_name_only_built_in_models_and_datasets() -> None:
    from fugue.core.workloads import workload_class
    from fugue.helpers.registries import DATASETS, MODELS

    for cfg in BUILTIN.values():
        for model, dataset in workload_class(cfg["type"]).model_dataset_pairs(cfg):
            assert model in MODELS
            assert dataset in DATASETS


def test_a_built_in_experiment_is_reachable_without_any_stored_file(
    monkeypatch, tmp_path
) -> None:
    """The whole point: a plain install has no registry directory yet."""
    monkeypatch.setenv(paths.REGISTRY_DIR_ENV, str(tmp_path / "nothing-here"))
    Registries.reset_runs_cache()
    assert catalogue()["demo-ensemble"]["model"] == "resnet18"
    assert "demo-ensemble" in Registries.RUNS


def test_an_absent_stored_file_reads_as_empty(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(paths.REGISTRY_DIR_ENV, str(tmp_path))
    assert stored() == {}


# ── What you add ─────────────────────────────────────────────────────────────


def test_your_own_file_adds_to_the_catalogue(monkeypatch, tmp_path) -> None:
    (tmp_path / "experiments.json").write_text(
        json.dumps({"X01": {"type": "ensemble", "committee_size": 2}})
    )
    monkeypatch.setenv(paths.REGISTRY_DIR_ENV, str(tmp_path))
    Registries.reset_runs_cache()
    merged = catalogue()
    assert merged["X01"]["committee_size"] == 2
    assert "demo-ensemble" in merged  # and the built-ins are still there


def test_your_own_file_wins_on_an_id_that_already_exists(
    monkeypatch, tmp_path, capsys
) -> None:
    """It is your file and you wrote the id deliberately — but recorded runs
    under that id describe the definition that was in place when they ran, so
    it says so."""
    (tmp_path / "experiments.json").write_text(
        json.dumps({"demo-cv": {"type": "cv", "folds": 9}})
    )
    monkeypatch.setenv(paths.REGISTRY_DIR_ENV, str(tmp_path))
    Registries.reset_runs_cache()
    assert Registries.RUNS["demo-cv"]["folds"] == 9
    assert "demo-cv redefined" in capsys.readouterr().out


def test_a_plugin_can_register_one() -> None:
    register_experiment("P01", {"type": "ensemble", "committee_size": 3})
    assert registered()["P01"]["committee_size"] == 3
    assert "P01" in catalogue()


def test_a_plugin_cannot_take_an_id_that_is_taken() -> None:
    with pytest.raises(ValueError, match="already defined"):
        register_experiment("demo-cv", {"type": "cv", "folds": 2})


def test_the_catalogue_resolves_on_first_read_not_at_import(
    monkeypatch, tmp_path
) -> None:
    """A plugin loaded after ``helpers.registries`` would otherwise define
    experiments nobody ever sees."""
    monkeypatch.setenv(paths.REGISTRY_DIR_ENV, str(tmp_path))
    Registries.reset_runs_cache()
    register_experiment("P02", {"type": "ensemble", "committee_size": 1})
    assert "P02" in Registries.RUNS


# ── Nothing is searched for elsewhere ────────────────────────────────────────


def test_moving_the_directory_starts_from_nothing_stored(monkeypatch, tmp_path) -> None:
    """Point it somewhere new and the tool builds up from there — it does not
    go looking for the file it used to read."""
    monkeypatch.setenv(paths.REGISTRY_DIR_ENV, str(tmp_path / "elsewhere"))
    Registries.reset_runs_cache()
    assert stored() == {}
    assert catalogue() == registered()
