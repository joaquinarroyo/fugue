"""What a Ray Tune trial's last report becomes in the results.

FIFO trials now evaluate once at the end, train side included, like seq, mp and
the unified model; a pruning scheduler's trials report validation only, every
epoch. The row has to carry whichever the trial reported, and no train metric
it did not.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from fugue.core.executors.ray import RayExecutor
from fugue.helpers.hardware import HardwareInfo
from fugue.helpers.splitting import SplitSpec
from fugue.helpers.training import JobSpec, TrainingManager


def _result(metrics: dict) -> SimpleNamespace:
    job = JobSpec(
        job_id="E12_t0",
        exp_id="E12",
        dataset="cifar10",
        model="resnet18",
        batch_size=64,
        epochs=5,
        lr=0.01,
        split=SplitSpec(kind="holdout", split_id=0),
    )
    config = {"job_dict": TrainingManager.job_to_ray_dict(job, seed=0, gpu_index=0)}
    return SimpleNamespace(error=None, metrics=metrics, config=config)


@pytest.fixture(autouse=True)
def _no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(HardwareInfo, "get_env_info", lambda gpu_index=0: {})


def test_a_fifo_trial_carries_its_final_train_metrics() -> None:
    row = RayExecutor._build_result_from_tune(
        _result(
            {
                "val_loss": 1.1,
                "val_acc": 0.6,
                "train_loss": 0.9,
                "train_acc": 0.7,
                "epoch": 4,
                "total_time_s": 50.0,
                "total_samples": 200000,
            }
        )
    )
    assert row["final_train_loss"] == 0.9
    assert row["final_train_acc"] == 0.7
    assert row["final_val_acc"] == 0.6
    assert row["epochs_run"] == 5
    assert row["early_stopped"] is False


def test_a_pruned_trial_reports_no_train_metrics() -> None:
    row = RayExecutor._build_result_from_tune(
        _result(
            {
                "val_loss": 2.0,
                "val_acc": 0.3,
                "epoch": 1,
                "total_time_s": 20.0,
                "total_samples": 80000,
            }
        )
    )
    assert row["final_train_loss"] is None
    assert row["final_train_acc"] is None
    assert row["epochs_run"] == 2
    assert row["early_stopped"] is True
