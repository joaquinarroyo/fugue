"""Workers are budgeted per DataLoader, for every executor.

An MPS or Ray job is one process with one loader, so per job and per loader
coincide. The unified model is one process that feeds one loader per data
partition (``loader_count``): the estimator charges its main process and RAM
once and its workers once per loader, and the bucket gives each loader that
count. It used to plan for one loader and split the result among K folds.
"""

from __future__ import annotations

import pytest

from fugue.helpers.layout import (
    HardwareBudget,
    Layout,
    estimate_max_parallel,
    optimize_cluster_layout,
    workers_for_concurrency,
)
from fugue.helpers.splitting import SplitSpec
from fugue.strategies.unified_model import loader_count
from fugue.training.trainer import JobSpec

BOX = HardwareBudget(cpus=8, ram_mb=28000, vram_mb=15000)


def _job(split: SplitSpec, i: int = 0) -> JobSpec:
    return JobSpec(
        job_id=f"j{i}",
        exp_id="E",
        dataset="cifar10",
        model="resnet18",
        batch_size=32,
        epochs=1,
        lr=0.01,
        split=split,
    )


def test_one_loader_per_partition() -> None:
    shared = [_job(SplitSpec(kind="fixed"), i) for i in range(3)]
    folds = [_job(SplitSpec(kind="kfold", split_id=i, k=5), i) for i in range(5)]
    assert loader_count(shared) == 1
    assert loader_count(folds) == 5
    assert loader_count([]) == 0


def test_workers_are_charged_per_loader() -> None:
    """The same workers on five loaders cost five times the CPU of one."""

    def at(loaders: int) -> int:
        return estimate_max_parallel(
            vram_mb=500,
            ram_mb=1500,
            num_workers=6,
            gpu_index=0,
            verbose=False,
            _cached_ram=28000,
            _cached_vram=15000,
            _cached_cpus=8,
            loaders_per_unit=loaders,
            process_vram_mb=150,
            worker_ram_mb=200,
        )

    one, five = at(1), at(5)
    assert five < one


def test_one_process_with_five_loaders_gets_its_own_per_loader_count() -> None:
    """E10's shape: the unified model's single process, five fold loaders.

    CPU model: 0.5 + 2 * W * 0.25 * 5 <= 16 cores-equivalent gives W = 6.
    One loader alone would be capped only by the 8 cores.
    """
    five = optimize_cluster_layout(
        vram_mb=1200,
        ram_mb=1900,
        gpu_index=0,
        max_jobs=1,
        hardware=BOX,
        verbose=False,
        loaders_per_unit=5,
        process_vram_mb=150,
        worker_ram_mb=200,
    )
    one = optimize_cluster_layout(
        vram_mb=1200,
        ram_mb=1900,
        gpu_index=0,
        max_jobs=1,
        hardware=BOX,
        verbose=False,
        process_vram_mb=150,
        worker_ram_mb=200,
    )
    assert five == Layout(units=1, workers=6)
    assert one == Layout(units=1, workers=8)


@pytest.mark.parametrize("loaders, expected", [(1, 8), (5, 6)])
def test_the_unprofiled_rule_divides_by_loaders(
    monkeypatch: pytest.MonkeyPatch, loaders: int, expected: int
) -> None:
    import os

    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert workers_for_concurrency(1, loaders) == expected


def test_the_simulator_plans_with_the_experiments_own_jobs() -> None:
    """``fugue simulate`` hands the strategy the experiment's jobs, so the
    unified model counts their loaders as it does when it runs."""
    from fugue.profiling.sim_layouts import _experiment_jobs
    from fugue.strategies.unified_model import _loaders_in

    assert _loaders_in(_experiment_jobs("E10")) == 5  # CV, five folds
    assert _loaders_in(_experiment_jobs("E02")) == 1  # ensemble, one shared loader
    assert _loaders_in(_experiment_jobs("E12")) == 2  # HPO: one per batch size
