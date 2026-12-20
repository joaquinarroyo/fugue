"""Tests for core.workloads — pure job-generation logic, no GPU."""

from __future__ import annotations

import pytest

from fugue.core.workloads import (
    CVWorkload,
    EnsembleWorkload,
    HPOWorkload,
    MultiModelWorkload,
)
from fugue.helpers.registries import Registries

# ── EnsembleWorkload ─────────────────────────────────────────────────────────


def test_ensemble_generates_one_job_per_committee_member() -> None:
    spec = Registries.RUNS["exp01"]
    n = spec["committee_size"]
    jobs = EnsembleWorkload().generate_jobs("exp01")
    assert len(jobs) == n
    assert {j.job_id for j in jobs} == {f"exp01_ens_s{s}" for s in range(n)}


def test_ensemble_uses_fixed_split_for_all_members() -> None:
    jobs = EnsembleWorkload().generate_jobs("exp01")
    for j in jobs:
        assert j.split.kind == "fixed"


def test_ensemble_propagates_compile_flag() -> None:
    jobs = EnsembleWorkload().generate_jobs("exp01", compile=True)
    assert all(j.compile is True for j in jobs)


def test_ensemble_pulls_dataset_model_from_registry() -> None:
    spec = Registries.RUNS["exp01"]
    jobs = EnsembleWorkload().generate_jobs("exp01")
    assert all(j.dataset == spec["dataset"] for j in jobs)
    assert all(j.model == spec["model"] for j in jobs)
    assert all(j.batch_size == spec["batch_size"] for j in jobs)
    assert all(j.epochs == spec["epochs"] for j in jobs)


def test_ensemble_missing_committee_size_raises(monkeypatch) -> None:
    monkeypatch.setitem(Registries.RUNS, "E_FAKE", {"dataset": "mnist", "model": "mlp"})
    with pytest.raises(ValueError, match="committee_size"):
        EnsembleWorkload().generate_jobs("E_FAKE")


# ── CVWorkload ───────────────────────────────────────────────────────────────


def test_cv_generates_k_folds() -> None:
    spec = Registries.RUNS["exp07"]
    k = spec["folds"]
    jobs = CVWorkload().generate_jobs("exp07")
    assert len(jobs) == k
    for fold, j in enumerate(jobs):
        assert j.split.kind == "kfold"
        assert j.split.split_id == fold
        assert j.split.k == k


def test_cv_split_seed_is_propagated() -> None:
    jobs = CVWorkload().generate_jobs("exp07", split_seed=99)
    assert all(j.split.seed == 99 for j in jobs)


def test_cv_missing_folds_raises(monkeypatch) -> None:
    monkeypatch.setitem(
        Registries.RUNS, "E_FAKE_CV", {"dataset": "mnist", "model": "mlp"}
    )
    with pytest.raises(ValueError, match="folds"):
        CVWorkload().generate_jobs("E_FAKE_CV")


# ── HPOWorkload ──────────────────────────────────────────────────────────────


def test_hpo_search_space_cartesian_product() -> None:
    space: dict[str, list] = {"lr": [0.01, 0.001], "batch_size": [32, 64, 128]}
    trials = HPOWorkload._search_space(space)
    assert len(trials) == 6  # 2 * 3
    # Every combination present exactly once
    seen = {(t["lr"], t["batch_size"]) for t in trials}
    assert seen == {
        (0.01, 32),
        (0.01, 64),
        (0.01, 128),
        (0.001, 32),
        (0.001, 64),
        (0.001, 128),
    }


def test_hpo_generates_one_job_per_trial() -> None:
    spec = Registries.RUNS["exp12"]
    n_trials = 1
    for vals in spec["search_space"].values():
        n_trials *= len(vals)
    jobs = HPOWorkload().generate_jobs("exp12")
    assert len(jobs) == n_trials


def test_hpo_uses_holdout_split() -> None:
    jobs = HPOWorkload().generate_jobs("exp12")
    for j in jobs:
        assert j.split.kind == "holdout"
        assert j.split.holdout == 0.2


def test_hpo_each_trial_has_unique_split_id() -> None:
    jobs = HPOWorkload().generate_jobs("exp12")
    ids = [j.split.split_id for j in jobs]
    assert len(set(ids)) == len(ids)


def test_hpo_overrides_apply_per_trial() -> None:
    jobs = HPOWorkload().generate_jobs("exp12")
    space = Registries.RUNS["exp12"]["search_space"]
    if "batch_size" in space:
        seen_bs = {j.batch_size for j in jobs}
        assert seen_bs.issubset(set(space["batch_size"]))
    if "lr" in space:
        seen_lr = {j.lr for j in jobs}
        assert seen_lr.issubset(set(space["lr"]))


def test_hpo_missing_search_space_raises(monkeypatch) -> None:
    monkeypatch.setitem(
        Registries.RUNS,
        "E_FAKE_HPO",
        {"dataset": "mnist", "model": "mlp", "batch_size": 32, "epochs": 1, "lr": 0.01},
    )
    with pytest.raises(ValueError, match="search space"):
        HPOWorkload().generate_jobs("E_FAKE_HPO")


# ── MultiModelWorkload ───────────────────────────────────────────────────────


def test_multi_model_one_job_per_models_entry() -> None:
    spec = Registries.RUNS["exp16"]
    jobs = MultiModelWorkload().generate_jobs("exp16")
    assert len(jobs) == len(spec["models"])
    for idx, (entry, job) in enumerate(zip(spec["models"], jobs)):
        assert job.model == entry["name"]
        assert job.dataset == entry["dataset"]
        assert job.batch_size == entry["batch_size"]
        assert job.epochs == entry["epochs"]
        assert job.lr == entry["lr"]
        assert job.job_id == f"exp16_m{idx}_{entry['name']}"


def test_multi_model_uses_fixed_split() -> None:
    jobs = MultiModelWorkload().generate_jobs("exp16")
    assert all(j.split.kind == "fixed" for j in jobs)


def test_multi_model_falls_back_to_top_level_amp_task() -> None:
    spec = Registries.RUNS["exp16"]
    expected_amp = spec.get("amp", False)
    jobs = MultiModelWorkload().generate_jobs("exp16")
    # exp16's models don't override amp, so they inherit from the top-level field
    assert all(j.amp == expected_amp for j in jobs)


def test_multi_model_optimizer_kwargs_become_tuple() -> None:
    jobs = MultiModelWorkload().generate_jobs("exp16")
    # Frozen dataclass requires hashable optimizer_kwargs → tuple of pairs
    assert all(isinstance(j.optimizer_kwargs, tuple) for j in jobs)


def test_multi_model_missing_models_raises(monkeypatch) -> None:
    monkeypatch.setitem(
        Registries.RUNS,
        "E_FAKE_MM",
        {"type": "multi_model", "dataset": "mnist", "model": "mlp"},
    )
    with pytest.raises(ValueError, match="models"):
        MultiModelWorkload().generate_jobs("E_FAKE_MM")


def test_multi_model_entry_missing_name_or_dataset_raises(monkeypatch) -> None:
    monkeypatch.setitem(
        Registries.RUNS,
        "E_FAKE_MM2",
        {"type": "multi_model", "models": [{"name": "mlp"}]},
    )
    with pytest.raises(ValueError, match="must specify 'name' and 'dataset'"):
        MultiModelWorkload().generate_jobs("E_FAKE_MM2")


def test_multi_model_propagates_compile_flag() -> None:
    jobs = MultiModelWorkload().generate_jobs("exp16", compile=True)
    assert all(j.compile is True for j in jobs)


def test_every_workload_documents_itself() -> None:
    """HPOWorkload's docstring had drifted below a method, which makes it a
    no-op string expression and leaves the class undocumented."""
    from fugue.core.workloads import workload_class, workload_slugs

    for slug in workload_slugs():
        assert workload_class(slug).__doc__, f"workload {slug!r} has no docstring"


# ── A workload builds its own ad-hoc config ──────────────────────────────────


def test_each_workload_adds_what_its_required_keys_declare() -> None:
    """The CLI used to decide this with an if-chain over the four built-in
    slugs, so ``--type`` accepted a registered fifth workload and then handed
    it a config missing its own keys."""
    import argparse

    from fugue.core.workloads import workload_class, workload_slugs

    args = argparse.Namespace(
        k=7,
        search_space=["lr=0.1,0.01"],
        model=["m1", "m2"],
        dataset=["d1", "d2"],
    )
    # What the CLI puts in `common` for every workload.
    common = {
        "model": "m1",
        "dataset": "d1",
        "batch_size": 32,
        "epochs": 1,
        "lr": 0.01,
    }

    for slug in workload_slugs():
        cls = workload_class(slug)
        cfg = {"type": slug, **cls.adhoc_config(common, args)}
        assert not cls.validate("X01", cfg), f"{slug}: {cls.validate('X01', cfg)}"


def test_a_workload_that_pairs_models_says_so_rather_than_being_named() -> None:
    from fugue.core.workloads import workload_class

    assert workload_class("multi_model").pairs_models_with_datasets
    assert not workload_class("ensemble").pairs_models_with_datasets


def test_an_hpo_config_without_a_search_space_is_refused() -> None:
    import argparse

    import pytest as _pytest

    from fugue.core.workloads import workload_class

    args = argparse.Namespace(k=3, search_space=None, model=["m"], dataset=["d"])
    with _pytest.raises(SystemExit, match="--search-space"):
        workload_class("hpo").adhoc_config({"model": "m", "dataset": "d"}, args)


def test_a_top_level_grad_clip_reaches_every_workload(monkeypatch) -> None:
    """Only multi_model read it: the others trained without clipping."""
    base = {"dataset": "mnist", "model": "mlp", "batch_size": 8, "epochs": 1}
    cfg = {**base, "lr": 0.1, "committee_size": 2, "grad_clip": 0.5}
    monkeypatch.setitem(Registries.RUNS, "E_FAKE_CLIP", cfg)
    jobs = EnsembleWorkload().generate_jobs("E_FAKE_CLIP")
    assert [j.grad_clip for j in jobs] == [0.5, 0.5]


def test_multi_model_rejects_an_unknown_task(monkeypatch) -> None:
    entry = {"name": "mlp", "dataset": "mnist", "task": "nope"}
    cfg = {"type": "multi_model", "batch_size": 8, "epochs": 1, "lr": 0.1}
    monkeypatch.setitem(Registries.RUNS, "E_FAKE_TASK", {**cfg, "models": [entry]})
    with pytest.raises(ValueError, match="nope"):
        MultiModelWorkload().generate_jobs("E_FAKE_TASK")
