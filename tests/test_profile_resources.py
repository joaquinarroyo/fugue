"""Tests for the parts of profiling.profile_resources that need no GPU.

The module was at 0% coverage because profiling itself runs real training
loops and reads NVML. But the decisions around that — which (model, dataset)
pairs to profile, and how a sequence of memory readings becomes the cold and
warm costs the concurrency estimator consumes — are ordinary functions, and
they are where a mistake silently changes how many jobs get scheduled.
"""

from __future__ import annotations

import pytest

from fugue.helpers.registries import Registries
from fugue.profiling import profile_resources as pr
from fugue.profiling.profile_resources import (
    _compute_marginal_costs,
    build_profile_configs,
)

# ── Pair discovery ───────────────────────────────────────────────────────────


def test_every_experiment_pair_is_covered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        Registries,
        "_runs",
        {
            "exp01": {
                "type": "ensemble",
                "model": "resnet18",
                "dataset": "cifar10",
                "batch_size": 128,
                "lr": 0.01,
                "amp": True,
            },
            "exp02": {
                "type": "cv",
                "model": "mlp",
                "dataset": "mnist",
                "batch_size": 64,
                "lr": 0.001,
                "amp": False,
            },
        },
    )
    configs = build_profile_configs()
    pairs = {(c["model"], c["dataset"]) for c in configs}
    assert pairs == {("resnet18", "cifar10"), ("mlp", "mnist")}


def test_a_repeated_pair_is_profiled_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Profiling is expensive; two experiments on the same pair share a profile."""
    monkeypatch.setattr(
        Registries,
        "_runs",
        {
            "exp01": {
                "type": "ensemble",
                "model": "resnet18",
                "dataset": "cifar10",
                "batch_size": 64,
                "lr": 0.01,
                "amp": True,
            },
            "exp02": {
                "type": "cv",
                "model": "resnet18",
                "dataset": "cifar10",
                "batch_size": 128,
                "lr": 0.01,
                "amp": True,
            },
        },
    )
    configs = build_profile_configs()
    assert len(configs) == 1


def test_a_repeated_pair_keeps_the_largest_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The profile has to bound the worst case, so the bigger batch wins —
    profiling at 64 and then running at 128 would understate VRAM."""
    monkeypatch.setattr(
        Registries,
        "_runs",
        {
            "exp01": {
                "type": "ensemble",
                "model": "resnet18",
                "dataset": "cifar10",
                "batch_size": 64,
                "lr": 0.01,
                "amp": True,
            },
            "exp02": {
                "type": "cv",
                "model": "resnet18",
                "dataset": "cifar10",
                "batch_size": 256,
                "lr": 0.01,
                "amp": True,
            },
        },
    )
    assert build_profile_configs()[0]["batch_size"] == 256


def test_multi_model_experiments_expand_to_one_config_per_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """exp16/exp17 carry a list of models instead of scalar keys; each needs its
    own profile or the heterogeneous workloads cannot be scheduled."""
    monkeypatch.setattr(
        Registries,
        "_runs",
        {
            "exp16": {
                "type": "multi_model",
                "amp": True,
                "models": [
                    {
                        "name": "simplecnn",
                        "dataset": "mnist",
                        "batch_size": 256,
                        "lr": 0.01,
                    },
                    {
                        "name": "resnet18",
                        "dataset": "cifar10",
                        "batch_size": 128,
                        "lr": 0.001,
                    },
                ],
            }
        },
    )
    pairs = {(c["model"], c["dataset"]) for c in build_profile_configs()}
    assert pairs == {("simplecnn", "mnist"), ("resnet18", "cifar10")}


def test_configs_carry_what_the_profiler_needs_to_train(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        Registries,
        "_runs",
        {
            "exp01": {
                "type": "ensemble",
                "model": "resnet18",
                "dataset": "cifar10",
                "batch_size": 128,
                "lr": 0.01,
                "amp": True,
            },
        },
    )
    cfg = build_profile_configs()[0]
    assert set(cfg) >= {"model", "dataset", "batch_size", "lr", "amp", "task"}


def test_the_shipped_registry_produces_the_profiled_pairs() -> None:
    """Sanity check against the real registry: every pair the experiments use
    must be discoverable, or `--filter <pair>` would have nothing to match."""
    pairs = {f"{c['model']}__{c['dataset']}" for c in build_profile_configs()}
    assert "resnet18__cifar10" in pairs
    assert "resnet50__cifar100" in pairs


# ── Cold vs warm memory accounting ───────────────────────────────────────────


def test_first_cost_is_cold_and_the_rest_are_warm() -> None:
    """The estimator models N = 1 + floor((RAM - first) / marginal): the first
    process pays a cold page cache, later ones do not."""
    costs, marginal = _compute_marginal_costs(1000.0, [900.0, 850.0, 800.0])
    assert costs == [100.0, 50.0, 50.0]
    assert marginal == pytest.approx(50.0)


def test_marginal_falls_back_to_the_only_cost_when_alone() -> None:
    costs, marginal = _compute_marginal_costs(1000.0, [880.0])
    assert costs == [120.0]
    assert marginal == pytest.approx(120.0)


def test_memory_going_up_is_clamped_to_zero() -> None:
    """MemAvailable can rise between samples when something else exits; a
    negative cost would inflate the job count the estimator allows."""
    costs, marginal = _compute_marginal_costs(1000.0, [900.0, 950.0])
    assert costs == [100.0, 0.0]
    assert marginal == pytest.approx(0.0)


def test_marginal_is_the_mean_of_the_warm_deltas() -> None:
    _, marginal = _compute_marginal_costs(1000.0, [900.0, 880.0, 820.0])
    # warm deltas are 20 and 60
    assert marginal == pytest.approx(40.0)


# ── Profiling a pair that is in no experiment ────────────────────────────────


def test_a_pair_outside_the_catalogue_can_be_profiled() -> None:
    """The configs are read off the experiment catalogue, so a model and
    dataset used only in an ad-hoc `fugue run --model X --dataset Y` had
    nothing to match and could never be measured — which left it permanently
    unestimated."""
    args = pr.build_parser().parse_args(
        ["--model", "my_net", "--dataset", "my_data", "--batch-size", "64"]
    )
    configs = pr.select_configs(args)
    assert configs == [
        {
            "model": "my_net",
            "dataset": "my_data",
            "batch_size": 64,
            "lr": 0.01,
            "amp": False,
            "task": "classification",
        }
    ]


def test_model_and_dataset_go_together() -> None:
    with pytest.raises(SystemExit, match="go together"):
        pr.main(["--model", "my_net"])


def test_an_unmatched_filter_says_how_to_profile_it_anyway() -> None:
    with pytest.raises(SystemExit, match="fugue profile --model M --dataset D"):
        pr.main(["--filter", "nothing__here"])


def test_the_profiler_creates_the_directory_it_writes_into(tmp_path) -> None:
    """``registry/`` holds what you define and measure, and measuring is often
    the first thing to put anything in it — so on a fresh machine the
    directory does not exist yet, and `open(..., "w")` cannot create it.
    Found on a VM created minutes earlier, which is the only place it happens.
    """
    import json

    target = tmp_path / "does-not-exist-yet" / "ram_profiles.json"
    assert not target.parent.exists()

    # The two lines the profiler ends with.
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w") as fh:
        json.dump({"nvidia-l4": {"m__d": {"vram_mb": 1.0}}}, fh)

    assert json.loads(target.read_text())["nvidia-l4"]["m__d"]["vram_mb"] == 1.0

    import inspect

    src = inspect.getsource(pr.main)
    assert "output_path.parent.mkdir(parents=True, exist_ok=True)" in src


# ── Compile mode ─────────────────────────────────────────────────────────────


def test_compiled_profiles_measure_the_mode_the_runs_use() -> None:
    """A compiled profile measured in another mode than the runs budgets for a
    configuration that never executes: until 2026-11 the profiler compiled in
    torch.compile's default while the unified model ran reduce-overhead."""
    from fugue.helpers.compiling import DEFAULT_COMPILE_MODE

    assert pr.build_parser().parse_args([]).compile_mode == DEFAULT_COMPILE_MODE
    args = pr.build_parser().parse_args(["--compile-mode", "default"])
    assert args.compile_mode == "default"
