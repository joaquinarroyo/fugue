"""Tests for RayExecutor's scheduling decisions, with the cluster mocked out.

Ray itself needs a GPU host, but what decides how many trials run at once is
plain arithmetic over the RAM/VRAM profiles: a two-pass layout estimate whose
second pass charges the per-worker overhead the first pass discovered.

Getting it wrong is quiet and expensive — too many slots and the campaign OOMs
mid-run; too few and every reported speedup is understated.
"""

from __future__ import annotations

from typing import Any

import pytest

from fugue.core.executors import ray as ray_mod
from fugue.core.executors.ray import RayExecutor
from fugue.helpers.registries import Registries
from fugue.helpers.splitting import SplitSpec
from fugue.helpers.training import JobSpec


def _job(model: str = "resnet18", dataset: str = "cifar10", compile_: bool = False):
    return JobSpec(
        job_id=f"{model}_j",
        exp_id="E01",
        dataset=dataset,
        model=model,
        batch_size=64,
        epochs=1,
        lr=0.01,
        amp=False,
        split=SplitSpec(kind="fixed"),
        compile=compile_,
    )


PROFILES = {
    "resnet18__cifar10": {
        "vram_mb": 200.0,
        "ram_mb": 1000.0,
        "ram_mb_ray": 800.0,
        "ram_mb_ray_marginal": 400.0,
    },
    "resnet50__cifar100": {
        "vram_mb": 900.0,
        "ram_mb": 2000.0,
        "ram_mb_ray": 1800.0,
        "ram_mb_ray_marginal": 900.0,
    },
}


@pytest.fixture
def profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Registries, "_profiles", PROFILES, raising=False)


@pytest.fixture
def layouts(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record every layout request and answer with a fixed plan."""
    seen: list[dict[str, Any]] = []

    def fake_layout(**kwargs: Any) -> dict[str, int]:
        seen.append(kwargs)
        return {"jobs": 4, "workers": 2}

    monkeypatch.setattr(ray_mod, "optimize_cluster_layout", fake_layout)
    return seen


# ── Homogeneous jobs ─────────────────────────────────────────────────────────


def test_layout_is_estimated_in_two_passes(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    """One pass cannot know the per-worker overhead, because that depends on
    how many workers the pass itself decides to run."""
    RayExecutor()._estimate_parallelism([_job()] * 6, gpu_index=0, head_overhead_mb=500)
    assert len(layouts) == 2


def test_the_second_pass_charges_the_workers_the_first_one_implied(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    RayExecutor()._estimate_parallelism([_job()] * 6, gpu_index=0, head_overhead_mb=500)
    first, second = layouts
    assert first["ray_overhead_mb"] == 500
    # 4 jobs from the first pass, each carrying the worker overhead constant.
    expected = 500 + 4 * RayExecutor._RAY_WORKER_OVERHEAD_MB
    assert second["ray_overhead_mb"] == pytest.approx(expected)


def test_the_second_pass_caps_the_slots_at_the_job_count(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    """Spare headroom should become DataLoader workers, not phantom slots."""
    RayExecutor()._estimate_parallelism([_job()] * 3, gpu_index=0, head_overhead_mb=0)
    assert layouts[1]["max_jobs"] == 3
    assert "max_jobs" not in layouts[0] or layouts[0].get("max_jobs") is None


def test_homogeneous_jobs_use_their_single_profile(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    RayExecutor()._estimate_parallelism([_job()] * 2, gpu_index=0, head_overhead_mb=0)
    assert layouts[0]["vram_mb"] == pytest.approx(200.0)
    assert layouts[0]["ram_mb"] == pytest.approx(800.0)  # the ray-specific figure


def test_cpu_per_trial_divides_the_host(
    profiles: None, layouts: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ray_mod.os, "cpu_count", lambda: 16)
    _, _, cpu = RayExecutor()._estimate_parallelism(
        [_job()] * 6, gpu_index=0, head_overhead_mb=0
    )
    assert cpu == 4  # 16 cores over the 4 slots the layout granted


def test_cpu_per_trial_is_never_zero(
    profiles: None, layouts: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ray_mod.os, "cpu_count", lambda: 2)
    _, _, cpu = RayExecutor()._estimate_parallelism(
        [_job()] * 6, gpu_index=0, head_overhead_mb=0
    )
    assert cpu >= 1


# ── Heterogeneous jobs ───────────────────────────────────────────────────────


def test_heterogeneous_jobs_are_sized_by_the_heaviest_member(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    """Slots are uniform, so the biggest model sets the cost. Averaging would
    let the scheduler open a slot the ResNet-50 job cannot fit in."""
    jobs = [_job(), _job("resnet50", "cifar100")]
    RayExecutor()._estimate_parallelism(jobs, gpu_index=0, head_overhead_mb=0)
    assert layouts[0]["vram_mb"] == pytest.approx(900.0)
    assert layouts[0]["ram_mb"] == pytest.approx(1800.0)


def test_heterogeneous_marginal_is_the_largest_when_all_are_known(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    jobs = [_job(), _job("resnet50", "cifar100")]
    RayExecutor()._estimate_parallelism(jobs, gpu_index=0, head_overhead_mb=0)
    assert layouts[0]["ram_marginal_mb"] == pytest.approx(900.0)


def test_a_single_unknown_marginal_disables_the_two_value_model(
    monkeypatch: pytest.MonkeyPatch, layouts: list[dict[str, Any]]
) -> None:
    """The warm-cost model needs a marginal for every member; one gap and it
    must fall back to the uniform model rather than guess."""
    partial = {
        "resnet18__cifar10": PROFILES["resnet18__cifar10"],
        "resnet50__cifar100": {
            "vram_mb": 900.0,
            "ram_mb": 2000.0,
            "ram_mb_ray": 1800.0,
        },
    }
    monkeypatch.setattr(Registries, "_profiles", partial, raising=False)
    jobs = [_job(), _job("resnet50", "cifar100")]
    RayExecutor()._estimate_parallelism(jobs, gpu_index=0, head_overhead_mb=0)
    assert layouts[0]["ram_marginal_mb"] is None


def test_heterogeneity_is_detected_from_model_and_dataset() -> None:
    assert RayExecutor._is_heterogeneous([_job(), _job("resnet50", "cifar100")])
    assert not RayExecutor._is_heterogeneous([_job(), _job()])


# ── Pinned DataLoader workers ────────────────────────────────────────────────

_BOX = None  # built lazily; helpers.hardware is imported inside the tests


def test_pinned_workers_re_estimate_the_trial_count(
    monkeypatch: pytest.MonkeyPatch, layouts: list[dict[str, Any]]
) -> None:
    """The joint optimiser answers "N trials *at W workers*", because each
    worker costs CPU share and its own RAM. Keeping N and swapping in a
    different W is how a capped run OOMs anyway — the shared policy in
    ``ExecutionStrategy._resolve_layout`` re-estimates for exactly that
    reason, and Ray's profiled path was skipping it."""
    from fugue.helpers.hardware import HardwareBudget

    seen: list[dict[str, Any]] = []

    def fake_estimate(**kwargs: Any) -> int:
        seen.append(kwargs)
        return 3

    monkeypatch.setattr(ray_mod, "estimate_max_parallel", fake_estimate)
    layout = RayExecutor.plan_layout(
        vram_mb=200.0,
        ram_mb=800.0,
        ram_marginal_mb=None,
        K=8,
        gpu_index=0,
        head_overhead_mb=500,
        num_workers=6,
        hardware=HardwareBudget(
            cpus=8, ram_mb=26500, vram_mb=15000, cuda_context_mb=250
        ),
    )
    assert layout == {"jobs": 3, "workers": 6}
    assert seen[0]["num_workers"] == 6
    # It still pays the per-worker overhead the first pass discovered.
    assert seen[0]["ray_overhead_mb"] == pytest.approx(
        500 + 4 * RayExecutor._RAY_WORKER_OVERHEAD_MB
    )


def test_pinned_workers_cannot_ask_for_more_trials_than_jobs(
    monkeypatch: pytest.MonkeyPatch, layouts: list[dict[str, Any]]
) -> None:
    from fugue.helpers.hardware import HardwareBudget

    monkeypatch.setattr(ray_mod, "estimate_max_parallel", lambda **kw: 99)
    layout = RayExecutor.plan_layout(
        vram_mb=200.0,
        ram_mb=800.0,
        ram_marginal_mb=None,
        K=2,
        gpu_index=0,
        head_overhead_mb=0,
        num_workers=4,
        hardware=HardwareBudget(
            cpus=8, ram_mb=26500, vram_mb=15000, cuda_context_mb=250
        ),
    )
    assert layout["jobs"] == 2


def test_without_a_pin_the_layout_is_still_the_joint_optimum(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    """The default path must be untouched: two passes, no re-estimation."""
    eff, nw, _ = RayExecutor()._estimate_parallelism(
        [_job()] * 6, gpu_index=0, head_overhead_mb=500
    )
    assert (eff, nw) == (4, 2)
    assert len(layouts) == 2


# ── What ASHA will accept ────────────────────────────────────────────────────


def test_the_grace_period_never_outlasts_the_run() -> None:
    """ASHA asserts ``grace_period <= max_t``, and a one-epoch sweep asked for
    two. Unreachable while experiments came only from the registry, where the
    shortest sweep trains for five epochs — ``--epochs 1`` on the command line
    is what made it possible, and it died on a real GPU rather than here."""
    import inspect

    from fugue.core.executors.ray import RayExecutor

    src = inspect.getsource(RayExecutor._execute_hpo)
    assert "min(max_epochs, max(2, max_epochs // 2))" in src

    for epochs in (1, 2, 3, 10):
        grace = min(epochs, max(2, epochs // 2))
        assert 1 <= grace <= epochs, f"epochs={epochs} -> grace={grace}"


def test_asha_accepts_the_grace_period_for_a_one_epoch_sweep() -> None:
    pytest.importorskip("ray.tune")
    from fugue.core.executors.ray import RayExecutor

    # The call that raised: max_t=1 with the old grace period of 2.
    scheduler = RayExecutor._make_tune_scheduler("asha", 1, min(1, max(2, 0)))
    assert scheduler is not None
