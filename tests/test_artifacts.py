"""Tests for helpers.artifacts CSV/JSON persistence."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest

from helpers.artifacts import (
    GROUP_COLUMNS,
    INDIVIDUAL_COLUMNS,
    ArtifactManager,
)


@pytest.fixture
def chdir_tmp(tmp_path: Path):
    """Run each test in its own cwd so master CSVs land in tmp."""
    prev = os.getcwd()
    os.chdir(tmp_path)
    yield tmp_path
    os.chdir(prev)


def _individual_result(job_id: str = "j1") -> dict:
    return {
        "job_id": job_id,
        "exp_id": "E01",
        "config": {"dataset": "mnist", "model": "simplecnn"},
        "compile": False,
        "total_time_s": 1.23,
        "total_samples": 1000,
        "throughput_sps": 813.0,
        "gpu_util_mean": 50.0,
        "gpu_util_max": 80.0,
        "vram_peak_mb": 512.0,
        "energy_j": 100.0,
        "early_stopped": False,
        "epochs_run": 3,
    }


def _group_metrics(group_id: str = "g1") -> dict:
    return {
        "group_id": group_id,
        "exp_id": "E01",
        "executor": "seq",
        "compile": False,
        "mode": "ensemble",
        "size": "small",
        "K": 3,
        "max_parallel": 1,
        "num_workers": 2,
        "scheduler": None,
        "T_group": 5.0,
        "total_samples": 3000,
        "throughput_group": 600.0,
        "energy_group": 300.0,
        "gpu_util_mean": 50.0,
        "gpu_util_max": 80.0,
        "vram_peak_mb": 512.0,
        "timestamp": "2026-05-09T12:00:00",
    }


def test_save_run_writes_config_and_metrics(tmp_path: Path) -> None:
    run_dir = tmp_path / "run1"
    ArtifactManager.save_run(run_dir, _individual_result(), num_workers=2)

    config = json.loads((run_dir / "config.json").read_text())
    assert config["job_id"] == "j1"
    assert config["exp_id"] == "E01"

    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["total_time_s"] == 1.23
    assert metrics["num_workers"] == 2


def test_save_run_writes_gpu_samples_when_present(tmp_path: Path) -> None:
    res = _individual_result()
    res["gpu_samples"] = [
        {"t": 0.0, "gpu_util_pct": 10, "vram_mb": 100, "power_w": 50.0},
    ]
    ArtifactManager.save_run(tmp_path / "r", res, num_workers=0)
    assert (tmp_path / "r" / "gpu_samples.csv").exists()


def test_save_run_skips_gpu_samples_when_empty(tmp_path: Path) -> None:
    ArtifactManager.save_run(tmp_path / "r", _individual_result(), num_workers=0)
    assert not (tmp_path / "r" / "gpu_samples.csv").exists()


def test_save_group_summary(tmp_path: Path) -> None:
    ArtifactManager.save_group(
        tmp_path / "g",
        group_id="g1",
        group_metrics=_group_metrics(),
        individual_results=[_individual_result(), _individual_result("j2")],
    )
    summary = json.loads((tmp_path / "g" / "group_summary.json").read_text())
    assert summary["group_id"] == "g1"
    assert summary["job_ids"] == ["j1", "j2"]


def test_append_individual_creates_with_header(chdir_tmp: Path) -> None:
    ArtifactManager.append_individual(
        _individual_result(), group_id="g1", executor="seq", num_workers=2
    )
    path = chdir_tmp / "runs" / "master_individual.csv"
    assert path.exists()
    with path.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == INDIVIDUAL_COLUMNS
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["job_id"] == "j1"


def test_append_individual_appends_without_duplicate_header(chdir_tmp: Path) -> None:
    ArtifactManager.append_individual(_individual_result("a"), "g", "seq", 0)
    ArtifactManager.append_individual(_individual_result("b"), "g", "seq", 0)
    path = chdir_tmp / "runs" / "master_individual.csv"
    lines = path.read_text().splitlines()
    # header + 2 data rows
    assert len(lines) == 3
    assert lines[0].startswith("group_id")


def test_append_group_creates_with_header(chdir_tmp: Path) -> None:
    ArtifactManager.append_group(_group_metrics())
    path = chdir_tmp / "runs" / "master_groups.csv"
    assert path.exists()
    with path.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == GROUP_COLUMNS
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["group_id"] == "g1"


def test_append_group_default_unn_features_blank(chdir_tmp: Path) -> None:
    ArtifactManager.append_group(_group_metrics())
    with (chdir_tmp / "runs" / "master_groups.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["unn_features"] == ""
