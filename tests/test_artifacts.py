"""Tests for helpers.artifacts CSV/JSON persistence."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from fugue.helpers import paths
from fugue.helpers.artifacts import (
    GROUP_COLUMNS,
    INDIVIDUAL_COLUMNS,
    RunRecord,
    save_gpu_samples,
)


@pytest.fixture
def runs_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``$FUGUE_RUNS_DIR`` at a temp dir so tests never touch real runs.

    This used to chdir instead, because ``artifacts.py`` wrote to a
    CWD-relative ``Path("runs")``.  That relative path was itself the bug it
    was compensating for: a Ray Tune trial chdirs into a per-trial directory,
    so results scattered across the filesystem instead of accumulating.
    """
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    return tmp_path


def _write_job(
    result: dict, group_id: str, executor: str, num_workers: int | None
) -> None:
    """One job's row, written the way a run writes it."""
    group = {"group_id": group_id, "executor": executor, "num_workers": num_workers}
    RunRecord(group, [result]).write_jobs()


def _individual_result(job_id: str = "j1") -> dict:
    return {
        "job_id": job_id,
        "exp_id": "exp01",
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
        "exp_id": "exp01",
        "executor": "seq",
        "compile": False,
        "mode": "ensemble",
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


def test_gpu_samples_are_written_when_present(runs_tmp: Path) -> None:
    """The time series is the only per-job artifact left outside the CSVs."""
    res = _individual_result()
    res["gpu_samples"] = [
        {"t": 0.0, "gpu_util_pct": 10, "vram_mb": 100, "power_w": 50.0},
    ]
    save_gpu_samples(res, group_id="g1")
    assert (runs_tmp / "samples" / "g1__j1.csv").exists()


def test_no_samples_file_when_there_are_no_samples(runs_tmp: Path) -> None:
    save_gpu_samples(_individual_result(), group_id="g1")
    assert not (runs_tmp / "samples").exists()


def test_a_job_row_writes_no_per_run_tree(runs_tmp: Path) -> None:
    """Results are rows, not directories.

    The per-run ``<exp>/<timestamp>/<job>/`` tree held 4573 files for the
    504-run campaign and every field in it is now a column.
    """
    _write_job(_individual_result(), "g1", "seq", 2)
    RunRecord(_group_metrics(), [_individual_result()]).write_group()
    written = sorted(p.name for p in runs_tmp.iterdir())
    assert written == ["master_groups.csv", "master_individual.csv"]


def test_a_job_row_creates_with_header(runs_tmp: Path) -> None:
    _write_job(_individual_result(), group_id="g1", executor="seq", num_workers=2)
    path = runs_tmp / "master_individual.csv"
    assert path.exists()
    with path.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == INDIVIDUAL_COLUMNS
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["job_id"] == "j1"


def test_a_job_row_appends_without_duplicate_header(runs_tmp: Path) -> None:
    _write_job(_individual_result("a"), "g", "seq", 0)
    _write_job(_individual_result("b"), "g", "seq", 0)
    path = runs_tmp / "master_individual.csv"
    lines = path.read_text().splitlines()
    # header + 2 data rows
    assert len(lines) == 3
    assert lines[0].startswith("group_id")


def test_a_job_row_records_accuracy(runs_tmp: Path) -> None:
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
    _write_job(result, "g1", "seq", 2)
    with (runs_tmp / "master_individual.csv").open() as f:
        row = next(csv.DictReader(f))
    assert row["final_val_acc"] == "0.88"
    assert row["final_train_acc"] == "0.97"


def test_a_group_row_creates_with_header(runs_tmp: Path) -> None:
    RunRecord(_group_metrics()).write_group()
    path = runs_tmp / "master_groups.csv"
    assert path.exists()
    with path.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == GROUP_COLUMNS
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["group_id"] == "g1"


def test_an_experiment_records_its_own_fields_after_its_identity(
    runs_tmp: Path,
) -> None:
    """``size`` is no column of the tool's: an experiment that wants a label
    in its rows declares it under ``record``, and it lands after ``mode``,
    where the thesis's results have it."""
    RunRecord(_group_metrics("g1"), record={"size": "small"}).write_group()
    RunRecord(_group_metrics("g2")).write_group()
    with (runs_tmp / "master_groups.csv").open() as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    assert header[header.index("mode") + 1] == "size"
    assert "size" not in GROUP_COLUMNS
    assert [r["size"] for r in rows] == ["small", ""]


def test_a_group_row_default_features_blank(runs_tmp: Path) -> None:
    RunRecord(_group_metrics()).write_group()
    with (runs_tmp / "master_groups.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["features"] == ""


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

    _write_job(_individual_result("new"), "g", "seq", 0)

    with path.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == INDIVIDUAL_COLUMNS
        rows = list(reader)
    assert [r["job_id"] for r in rows] == ["old", "new"]
    # The pre-existing row keeps its values and gains blanks, not shifted ones.
    assert rows[0]["gpu_name"] == "x"
    assert rows[0]["final_val_acc"] == ""
    assert len(list(runs_tmp.glob("*.bak"))) == 1
    assert not list(runs_tmp.glob("*.partial"))


def test_a_new_column_reaches_a_file_with_an_unknown_one(runs_tmp: Path) -> None:
    """A column of a plugin that is not loaded made the file look foreign, and
    every column added since was dropped from the rows appended to it."""
    path = runs_tmp / "master_individual.csv"
    old = [c for c in INDIVIDUAL_COLUMNS if c != "final_val_acc"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*old, "plugin_col"])
        writer.writeheader()
        writer.writerow(dict.fromkeys(old, "x") | {"plugin_col": "kept"})

    _write_job(_individual_result("new") | {"final_val_acc": 0.9}, "g", "seq", 0)

    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert [r["plugin_col"] for r in rows] == ["kept", ""]
    assert [r["final_val_acc"] for r in rows] == ["", "0.9"]


def test_a_file_with_every_column_is_appended_to_as_it_is(runs_tmp: Path) -> None:
    path = runs_tmp / "master_individual.csv"
    header = ["plugin_col", *INDIVIDUAL_COLUMNS]
    path.write_text(",".join(header) + "\n")
    _write_job(_individual_result(), "g", "seq", 0)
    with path.open() as f:
        assert csv.DictReader(f).fieldnames == header
    assert not list(runs_tmp.glob("*.bak"))


def test_the_run_environment_reaches_the_group_row(runs_tmp: Path) -> None:
    """Every field of ``ENV_COLUMNS`` is a column and is filled from the jobs'
    ``env``. ``determinism`` was captured and dropped: the schema and the
    writer each had their own list, and neither named it."""
    from fugue.helpers.artifacts import ENV_COLUMNS

    assert set(ENV_COLUMNS) <= set(GROUP_COLUMNS)
    env = {"determinism": "deterministic", "gpu_name": "Tesla T4", "cpu_cores": 8}
    RunRecord(_group_metrics(), [{**_individual_result(), "env": env}]).write_group()
    with (runs_tmp / "master_groups.csv").open() as f:
        row = next(csv.DictReader(f))
    assert row["determinism"] == "deterministic"
    assert row["gpu_name"] == "Tesla T4"
    assert row["cpu_cores"] == "8"
    assert row["cuda_version"] == ""
