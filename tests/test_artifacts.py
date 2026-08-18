"""Tests for helpers.artifacts CSV/JSON persistence."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from helpers import paths
from helpers.artifacts import (
    GROUP_COLUMNS,
    INDIVIDUAL_COLUMNS,
    ArtifactManager,
)


@pytest.fixture
def runs_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``$TESINA_RUNS_DIR`` at a temp dir so tests never touch real runs.

    This used to chdir instead, because ``artifacts.py`` wrote to a
    CWD-relative ``Path("runs")``.  That relative path was itself the bug it
    was compensating for: a Ray Tune trial chdirs into a per-trial directory,
    so results scattered across the filesystem instead of accumulating.
    """
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    return tmp_path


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


def test_append_individual_creates_with_header(runs_tmp: Path) -> None:
    ArtifactManager.append_individual(
        _individual_result(), group_id="g1", executor="seq", num_workers=2
    )
    path = runs_tmp / "master_individual.csv"
    assert path.exists()
    with path.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == INDIVIDUAL_COLUMNS
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["job_id"] == "j1"


def test_append_individual_appends_without_duplicate_header(runs_tmp: Path) -> None:
    ArtifactManager.append_individual(_individual_result("a"), "g", "seq", 0)
    ArtifactManager.append_individual(_individual_result("b"), "g", "seq", 0)
    path = runs_tmp / "master_individual.csv"
    lines = path.read_text().splitlines()
    # header + 2 data rows
    assert len(lines) == 3
    assert lines[0].startswith("group_id")


def test_append_individual_records_accuracy(runs_tmp: Path) -> None:
    """Validation metrics must reach the CSV, not only each job's metrics.json.

    Losing them is not hypothetical: when the campaign VM was deleted, the
    per-run directories went with it and accuracy had to be recovered from
    dangling git blobs.
    """
    result = _individual_result()
    result |= {
        "final_train_loss": 0.11,
        "final_train_acc": 0.97,
        "final_val_loss": 0.31,
        "final_val_acc": 0.88,
    }
    ArtifactManager.append_individual(result, "g1", "seq", 2)
    with (runs_tmp / "master_individual.csv").open() as f:
        row = next(csv.DictReader(f))
    assert row["final_val_acc"] == "0.88"
    assert row["final_train_acc"] == "0.97"


def test_append_group_creates_with_header(runs_tmp: Path) -> None:
    ArtifactManager.append_group(_group_metrics())
    path = runs_tmp / "master_groups.csv"
    assert path.exists()
    with path.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == GROUP_COLUMNS
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["group_id"] == "g1"


def test_append_group_default_unn_features_blank(runs_tmp: Path) -> None:
    ArtifactManager.append_group(_group_metrics())
    with (runs_tmp / "master_groups.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["unn_features"] == ""


def test_append_upgrades_an_older_header_instead_of_misaligning(
    runs_tmp: Path,
) -> None:
    """A CSV written before a column was added must be migrated, not appended to.

    DictWriter writes positionally: appending a longer row onto a shorter
    header silently shifts every trailing value in every reader afterwards.
    """
    path = runs_tmp / "master_individual.csv"
    old_columns = [c for c in INDIVIDUAL_COLUMNS if not c.startswith("final_")]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=old_columns)
        writer.writeheader()
        writer.writerow(dict.fromkeys(old_columns, "x") | {"job_id": "old"})

    ArtifactManager.append_individual(_individual_result("new"), "g", "seq", 0)

    with path.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == INDIVIDUAL_COLUMNS
        rows = list(reader)
    assert [r["job_id"] for r in rows] == ["old", "new"]
    # The pre-existing row keeps its values and gains blanks, not shifted ones.
    assert rows[0]["gpu_name"] == "x"
    assert rows[0]["final_val_acc"] == ""
    assert path.with_suffix(".csv.pre-schema-upgrade.bak").exists()
