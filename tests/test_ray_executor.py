"""Tests for RayDispatcher's scheduling decisions, with the cluster mocked out.

Ray itself needs a GPU host, but what decides how many trials run at once is
plain arithmetic over the profile: one process per trial, each charged its
whole actor (``ram_mb_ray``, which includes Ray's worker runtime) and its own
process VRAM, after the head node's RAM, which the group pays once.

Getting it wrong is quiet and expensive — too many slots and the campaign OOMs
mid-run; too few and every reported speedup is understated.
"""

from __future__ import annotations

from typing import Any

import pytest

from fugue.helpers import layout as layout_mod
from fugue.helpers.layout import (
    Budget,
    HardwareBudget,
    Layout,
    ProfileBudget,
    plan_units,
)
from fugue.helpers.registries import Registries
from fugue.helpers.splitting import SplitSpec
from fugue.strategies.ray import RayDispatcher
from fugue.training.trainer import JobSpec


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
        "vram_process_mb": 140.0,
    },
    "resnet50__cifar100": {
        "vram_mb": 900.0,
        "ram_mb": 2000.0,
        "ram_mb_ray": 1800.0,
        "ram_mb_ray_marginal": 900.0,
        "vram_process_mb": 160.0,
    },
}

HOST = {"ram_worker_mb": 200.0, "ram_ray_head_mb": 500.0}

#: Cores to plan with and nothing else read: the registry's profiles, as each
#: test installs them, are what the layout is computed from.
BUDGET = Budget(HardwareBudget(cpus=8, ram_mb=None, vram_mb=None))


def _plan(dispatcher: RayDispatcher, jobs: list[JobSpec]) -> tuple[int, int]:
    layout = dispatcher.plan(jobs, BUDGET)
    return layout.units, layout.workers


@pytest.fixture
def profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Registries, "_profiles", PROFILES, raising=False)
    monkeypatch.setattr(Registries, "_host_profile", HOST, raising=False)


@pytest.fixture
def layouts(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record every layout request and answer with a fixed plan."""
    seen: list[dict[str, Any]] = []

    def fake_layout(**kwargs: Any) -> Layout:
        seen.append(kwargs)
        return Layout(units=4, workers=2)

    monkeypatch.setattr(layout_mod, "optimize_cluster_layout", fake_layout)
    return seen


# ── Homogeneous jobs ─────────────────────────────────────────────────────────


def test_layout_is_estimated_in_one_pass_capped_at_k(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    """Each actor's runtime is inside ``ram_mb_ray``, so nothing depends on a
    preliminary actor count: one pass, capped at the trial count."""
    _plan(RayDispatcher(), [_job()] * 3)
    assert len(layouts) == 1
    assert layouts[0]["max_jobs"] == 3


def test_only_the_head_is_charged_once(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    """The head comes from the profile; no per-actor runtime on top, which
    ``ram_mb_ray`` already holds."""
    _plan(RayDispatcher(), [_job()] * 6)
    assert layouts[0]["cost"].fixed_ram_mb == pytest.approx(500.0)
    assert layouts[0]["cost"].fixed_vram_mb == 0.0


def test_ray_charges_each_actor_its_own_process_vram(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    _plan(RayDispatcher(), [_job()] * 6)
    assert layouts[0]["cost"].process_vram_mb == pytest.approx(140.0)
    assert layouts[0]["cost"].worker_ram_mb == pytest.approx(200.0)


def test_a_compiled_run_reads_the_compiled_process_field(
    monkeypatch: pytest.MonkeyPatch, layouts: list[dict[str, Any]]
) -> None:
    compiled = {
        k: {**v, "vram_process_compiled_mb": 300.0} for k, v in PROFILES.items()
    }
    monkeypatch.setattr(Registries, "_profiles", compiled, raising=False)
    monkeypatch.setattr(Registries, "_host_profile", HOST, raising=False)
    _plan(RayDispatcher(), [_job(compile_=True)] * 2)
    assert layouts[0]["cost"].process_vram_mb == pytest.approx(300.0)


def test_homogeneous_jobs_use_their_single_profile(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    _plan(RayDispatcher(), [_job()] * 2)
    assert layouts[0]["vram_mb"] == pytest.approx(200.0)
    assert layouts[0]["cost"].ram_mb == pytest.approx(800.0)  # the ray-specific figure


# ── Incomplete profiles ──────────────────────────────────────────────────────


def test_ray_needs_its_host_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    missing = RayDispatcher.missing_profile_fields(
        {"resnet18__cifar10": PROFILES["resnet18__cifar10"]},
        {"ram_worker_mb": 200.0},
    )
    assert missing == ["_host.ram_ray_head_mb"]


def test_a_compiled_run_without_the_compiled_field_is_incomplete() -> None:
    missing = RayDispatcher.missing_profile_fields(
        {"resnet18__cifar10": PROFILES["resnet18__cifar10"]}, HOST, compiled=True
    )
    assert missing == ["resnet18__cifar10.vram_process_compiled_mb"]


def test_without_the_head_figure_every_trial_runs(
    monkeypatch: pytest.MonkeyPatch,
    layouts: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No constant stands in for the head: the profile is incomplete, so the
    group takes the no-profile path and launches K."""
    monkeypatch.setattr(Registries, "_profiles", PROFILES, raising=False)
    monkeypatch.setattr(
        Registries, "_host_profile", {"ram_worker_mb": 200.0}, raising=False
    )
    eff, _ = _plan(RayDispatcher(), [_job()] * 6)
    assert eff == 6
    assert layouts == []
    assert "_host.ram_ray_head_mb" in capsys.readouterr().out


# ── Heterogeneous jobs ───────────────────────────────────────────────────────


def test_heterogeneous_jobs_are_sized_by_the_heaviest_member(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    """Slots are uniform, so the biggest model sets the cost. Averaging would
    let the scheduler open a slot the ResNet-50 job cannot fit in."""
    jobs = [_job(), _job("resnet50", "cifar100")]
    _plan(RayDispatcher(), jobs)
    assert layouts[0]["vram_mb"] == pytest.approx(900.0)
    assert layouts[0]["cost"].ram_mb == pytest.approx(1800.0)
    assert layouts[0]["cost"].process_vram_mb == pytest.approx(160.0)


def test_heterogeneous_marginal_is_the_largest_when_all_are_known(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    jobs = [_job(), _job("resnet50", "cifar100")]
    _plan(RayDispatcher(), jobs)
    assert layouts[0]["cost"].ram_marginal_mb == pytest.approx(900.0)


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
            "vram_process_mb": 160.0,
        },
    }
    monkeypatch.setattr(Registries, "_profiles", partial, raising=False)
    monkeypatch.setattr(Registries, "_host_profile", HOST, raising=False)
    jobs = [_job(), _job("resnet50", "cifar100")]
    _plan(RayDispatcher(), jobs)
    assert layouts[0]["cost"].ram_marginal_mb is None


def test_heterogeneity_is_detected_from_model_and_dataset() -> None:
    assert RayDispatcher._is_heterogeneous([_job(), _job("resnet50", "cifar100")])
    assert not RayDispatcher._is_heterogeneous([_job(), _job()])


# ── Pinned DataLoader workers ────────────────────────────────────────────────


def _budget() -> ProfileBudget:
    return ProfileBudget(
        vram_mb=200.0,
        process_vram_mb=140.0,
        ram_mb=800.0,
        ram_marginal_mb=None,
        worker_ram_mb=200.0,
        fixed_ram_mb=500.0,
    )


def test_pinned_workers_re_estimate_the_trial_count(
    monkeypatch: pytest.MonkeyPatch, layouts: list[dict[str, Any]]
) -> None:
    """The joint optimiser answers "N trials *at W workers*", because each
    worker costs CPU share and its own RAM. Keeping N and swapping in a
    different W is how a capped run OOMs anyway."""
    seen: list[dict[str, Any]] = []

    def fake_estimate(**kwargs: Any) -> int:
        seen.append(kwargs)
        return 3

    monkeypatch.setattr(layout_mod, "estimate_max_parallel", fake_estimate)
    layout = plan_units(
        _budget(),
        HardwareBudget(cpus=8, ram_mb=26500, vram_mb=15000),
        max_jobs=8,
        num_workers=6,
        verbose=True,
    )
    assert layout == Layout(units=3, workers=6)
    assert seen[0]["num_workers"] == 6
    assert seen[0]["cost"].fixed_ram_mb == pytest.approx(500.0)
    assert layouts == []  # no joint optimisation when W is pinned


def test_pinned_workers_cannot_ask_for_more_trials_than_jobs(
    monkeypatch: pytest.MonkeyPatch, layouts: list[dict[str, Any]]
) -> None:
    monkeypatch.setattr(layout_mod, "estimate_max_parallel", lambda **kw: 99)
    layout = plan_units(
        _budget(),
        HardwareBudget(cpus=8, ram_mb=26500, vram_mb=15000),
        max_jobs=2,
        num_workers=4,
        verbose=True,
    )
    assert layout.units == 2


def test_without_a_pin_the_layout_is_still_the_joint_optimum(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    """Without a pin, one joint optimisation and no re-estimation."""
    eff, nw = _plan(RayDispatcher(), [_job()] * 6)
    assert (eff, nw) == (4, 2)
    assert len(layouts) == 1


def test_user_overrides_win_over_the_estimate(
    profiles: None, layouts: list[dict[str, Any]]
) -> None:
    eff, _ = _plan(RayDispatcher(max_parallel=6), [_job()] * 6)
    assert eff == 6


# ── What ASHA will accept ────────────────────────────────────────────────────


def test_the_grace_period_never_outlasts_the_run() -> None:
    """ASHA asserts ``grace_period <= max_t``, and a one-epoch sweep asked for
    two. Unreachable while experiments came only from the registry, where the
    shortest sweep trains for five epochs — ``--epochs 1`` on the command line
    is what made it possible, and it died on a real GPU rather than here."""
    import inspect

    from fugue.strategies.ray import RayDispatcher

    src = inspect.getsource(RayDispatcher._execute_hpo)
    assert "min(max_epochs, max(2, max_epochs // 2))" in src

    for epochs in (1, 2, 3, 10):
        grace = min(epochs, max(2, epochs // 2))
        assert 1 <= grace <= epochs, f"epochs={epochs} -> grace={grace}"


def test_asha_accepts_the_grace_period_for_a_one_epoch_sweep() -> None:
    pytest.importorskip("ray.tune")
    from fugue.strategies.ray import RayDispatcher

    # The call that raised: max_t=1 with the old grace period of 2.
    scheduler = RayDispatcher._make_tune_scheduler("asha", 1, min(1, max(2, 0)))
    assert scheduler is not None


def test_every_declared_scheduler_can_be_built() -> None:
    pytest.importorskip("ray.tune")
    from fugue.strategies import get_strategy

    for name in get_strategy("ray").options["scheduler"]:
        assert RayDispatcher._make_tune_scheduler(name, 4, 2) is not None
    with pytest.raises(ValueError, match="Unknown scheduler"):
        RayDispatcher._make_tune_scheduler("greedy", 4, 2)
