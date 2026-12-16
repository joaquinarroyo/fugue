"""Smoke test for SequentialDispatcher with a mocked ``run_unit``.

Verifies the executor's orchestration contract — iteration order, seed
incrementing, group_metrics aggregation — without touching CUDA or running
real training.
"""

from __future__ import annotations

import pytest

from fugue.helpers.splitting import SplitSpec
from fugue.strategies import SequentialDispatcher
from fugue.strategies import sequential as seq_mod
from fugue.training.trainer import JobSpec


def _make_jobs(n: int = 3, compile: bool = False) -> list[JobSpec]:
    return [
        JobSpec(
            job_id=f"j{i}",
            exp_id="E01",
            dataset="mnist",
            model="mlp",
            batch_size=32,
            epochs=1,
            lr=0.01,
            split=SplitSpec(kind="fixed"),
            compile=compile,
        )
        for i in range(n)
    ]


@pytest.fixture
def mocked_train_one(monkeypatch):
    """Patch ``run_unit`` to record calls and return canned data."""
    calls: list[dict] = []

    def fake_run_unit(slug, unit, opts):
        job, seed, gpu_index = unit.job, unit.seed, opts.gpu_index
        calls.append({"job_id": job.job_id, "seed": seed, "gpu_index": gpu_index})
        return [
            {
                "job_id": job.job_id,
                "exp_id": job.exp_id,
                "config": {"dataset": job.dataset, "model": job.model},
                "total_samples": 1000,
                "total_time_s": 0.5,
                "throughput_sps": 2000.0,
                "energy_j": 50.0,
                "compile": job.compile,
            }
        ]

    monkeypatch.setattr(seq_mod, "run_unit", fake_run_unit)
    return calls


def test_executes_one_call_per_job_in_order(mocked_train_one) -> None:
    jobs = _make_jobs(3)
    results, _ = SequentialDispatcher().dispatch(jobs, gpu_index=0, seed=100)
    assert len(results) == 3
    assert [c["job_id"] for c in mocked_train_one] == ["j0", "j1", "j2"]


def test_seed_is_incremented_per_job(mocked_train_one) -> None:
    jobs = _make_jobs(3)
    SequentialDispatcher().dispatch(jobs, gpu_index=0, seed=42)
    assert [c["seed"] for c in mocked_train_one] == [42, 43, 44]


def test_gpu_index_propagated_to_each_job(mocked_train_one) -> None:
    jobs = _make_jobs(2)
    SequentialDispatcher().dispatch(jobs, gpu_index=3, seed=0)
    assert all(c["gpu_index"] == 3 for c in mocked_train_one)


def test_group_metrics_schema(mocked_train_one) -> None:
    jobs = _make_jobs(3)
    _, group_metrics = SequentialDispatcher().dispatch(jobs, gpu_index=0, seed=0)
    expected_keys = {
        "group_id",
        "T_group",
        "total_samples",
        "throughput_group",
        "energy_group",
        "K",
        "executor",
        "compile",
        "num_workers",
    }
    assert expected_keys.issubset(group_metrics.keys())


def test_group_metrics_aggregations(mocked_train_one) -> None:
    jobs = _make_jobs(4)
    _, group_metrics = SequentialDispatcher().dispatch(jobs, gpu_index=0, seed=0)
    assert group_metrics["K"] == 4
    assert group_metrics["executor"] == "seq"
    assert group_metrics["total_samples"] == 4 * 1000
    assert group_metrics["energy_group"] == 4 * 50.0
    assert group_metrics["T_group"] > 0
    # throughput = total_samples / T_group; sanity check it's positive
    assert group_metrics["throughput_group"] > 0


def test_compile_flag_taken_from_first_job(mocked_train_one) -> None:
    _, group_metrics = SequentialDispatcher().dispatch(
        _make_jobs(2, compile=True), gpu_index=0, seed=0
    )
    assert group_metrics["compile"] is True

    _, group_metrics = SequentialDispatcher().dispatch(
        _make_jobs(2, compile=False), gpu_index=0, seed=0
    )
    assert group_metrics["compile"] is False


def test_compile_mode_taken_from_first_job_and_blank_when_not_compiled(
    mocked_train_one,
) -> None:
    import dataclasses

    jobs = [
        dataclasses.replace(j, compile_mode="default")
        for j in _make_jobs(2, compile=True)
    ]
    _, group_metrics = SequentialDispatcher().dispatch(jobs, gpu_index=0, seed=0)
    assert group_metrics["compile_mode"] == "default"

    _, group_metrics = SequentialDispatcher().dispatch(
        _make_jobs(2, compile=False), gpu_index=0, seed=0
    )
    assert group_metrics["compile_mode"] == ""


def test_group_id_starts_with_seq_prefix(mocked_train_one) -> None:
    _, group_metrics = SequentialDispatcher().dispatch(
        _make_jobs(1), gpu_index=0, seed=0
    )
    assert group_metrics["group_id"].startswith("seq_")


def test_handles_empty_job_list_gracefully(mocked_train_one) -> None:
    results, group_metrics = SequentialDispatcher().dispatch([], gpu_index=0, seed=0)
    assert results == []
    assert group_metrics["K"] == 0
    assert group_metrics["total_samples"] == 0
    assert group_metrics["energy_group"] == 0
    assert group_metrics["compile"] is False


def test_group_energy_is_measured_over_the_group_when_the_device_reports_it(
    mocked_train_one, monkeypatch
) -> None:
    """The whole group, one window — the same way every other executor reports it.

    It used to be the sum of the per-job windows, and those do not tile the
    group: between one job and the next this executor loads a dataset, builds a
    model and tears the previous one down, with nothing sampling the device. On
    the recorded campaign that gap is 48 s of 493 s at the median, so the
    baseline's energy came out about 2.5 % low — and it is the denominator of
    every energy ratio in the comparison.
    """
    measured = {
        "energy_j": 999.0,
        "gpu_util_mean": 42.0,
        "gpu_util_max": 88.0,
        "vram_peak_mb": 1234.0,
    }
    from fugue.helpers.hardware import GPUMonitor

    monkeypatch.setattr(GPUMonitor, "start", lambda self: None, raising=True)
    monkeypatch.setattr(GPUMonitor, "stop", lambda self: None, raising=True)
    monkeypatch.setattr(
        GPUMonitor, "summary", lambda self: dict(measured), raising=True
    )

    _, group_metrics = SequentialDispatcher().dispatch(
        _make_jobs(4), gpu_index=0, seed=0
    )
    # Not 4 x 50.0, which is what summing the per-job windows gives.
    assert group_metrics["energy_group"] == 999.0


def test_group_energy_falls_back_to_the_jobs_when_the_device_reports_nothing(
    mocked_train_one,
) -> None:
    """No NVML, no card, no samples: the per-job sum is still better than blank.

    This is the path every machine without a GPU takes, this suite included.
    """
    _, group_metrics = SequentialDispatcher().dispatch(
        _make_jobs(4), gpu_index=0, seed=0
    )
    assert group_metrics["energy_group"] == 4 * 50.0


def test_energy_is_blank_when_no_job_measured_it(monkeypatch) -> None:
    """`energy_j` may be None when GPU monitoring is disabled — must not crash.

    And must not answer 0 either: jobs ran, nothing measured their energy, and
    a 0 in that cell is a measurement that never happened — indistinguishable,
    once in the CSV, from a run that genuinely drew no power. None reads back
    as an empty cell, which is what "not measured" looks like everywhere else
    in these files.
    """

    def fake_run_unit(slug, unit, opts):
        return [
            {
                "job_id": unit.job.job_id,
                "total_samples": 100,
                "energy_j": None,
            }
        ]

    monkeypatch.setattr(seq_mod, "run_unit", fake_run_unit)
    _, gm = SequentialDispatcher().dispatch(_make_jobs(2), gpu_index=0, seed=0)
    assert gm["energy_group"] is None
