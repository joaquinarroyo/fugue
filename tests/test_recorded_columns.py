"""Who decides what a run writes into the master CSV.

Two ad-hoc mechanisms did this, neither reachable by a third party. Ray's
``scheduler`` was a named parameter on the shared metrics builder, so the base
class knew a concept only one executor has. The unified model's feature
signature was assigned onto the returned dict afterwards. Both names were then
written out by hand in the schema every executor's rows share.

An executor declares what it records and contributes the values; nobody else
names those columns.
"""

from __future__ import annotations

import csv

import pytest

from fugue.helpers import paths
from fugue.helpers.artifacts import GROUP_COLUMNS, RunRecord
from fugue.strategies import build_strategy, get_strategy, recorded_columns
from fugue.strategies.base import Strategy


def test_the_schema_is_the_union_of_what_the_executors_declare() -> None:
    for column in recorded_columns():
        assert column in GROUP_COLUMNS


def test_each_column_is_declared_by_the_executor_that_writes_it() -> None:
    assert get_strategy("ray").records == ("scheduler", "head_overhead_mb")
    assert get_strategy("unified_model").records == ("features",)
    assert get_strategy("seq").records == ()
    assert get_strategy("mp").records == ()


def test_the_shared_builder_no_longer_names_anyone_s_column() -> None:
    """It takes them as ``**recorded``, so a second executor with a column of
    its own needs no change here."""
    import inspect

    params = inspect.signature(Strategy.aggregate).parameters
    assert "scheduler" not in params
    assert "recorded" in params


def test_what_an_executor_records_reaches_the_metrics() -> None:
    metrics = build_strategy("ray").aggregate(
        [{"total_samples": 10}],
        group_id="g1",
        T_group=2.0,
        K=1,
        gpu_group={},
        units=1,
        workers=0,
        scheduler="asha",
    )
    assert metrics["scheduler"] == "asha"


def test_an_executor_that_records_nothing_leaves_the_columns_blank(
    tmp_path, monkeypatch
) -> None:
    """Readable in a spreadsheet, and the same thing the recorded campaign
    already holds for seq, mp and the unified model's scheduler."""
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    RunRecord(
        {"group_id": "g1", "exp_id": "exp01", "executor": "seq", "T_group": 1.0},
        [],
    ).write_group()
    with (tmp_path / "master_groups.csv").open(newline="") as fh:
        row = next(csv.DictReader(fh))
    for column in recorded_columns():
        assert row[column] == ""


def test_a_recorded_value_lands_in_its_column(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    RunRecord(
        {
            "group_id": "g2",
            "exp_id": "exp16",
            "executor": "unified_model",
            "features": "vf:1,s:0,fl:1",
        },
        [],
    ).write_group()
    with (tmp_path / "master_groups.csv").open(newline="") as fh:
        row = next(csv.DictReader(fh))
    # Read with csv, not by splitting on commas: the value contains them.
    assert row["features"] == "vf:1,s:0,fl:1"


def test_a_plugin_executor_gets_its_own_column(monkeypatch) -> None:
    from fugue.strategies import catalog as reg

    class Probe(reg.Strategy):
        slug = "probe_records"
        label = "Probe"
        implementation = "x:Y"
        trainer = "fugue.strategies.sequential:SequentialTrainer"
        records = ("probe_col",)

    monkeypatch.setitem(reg.STRATEGIES._entries, "probe_records", Probe)
    assert "probe_col" in reg.recorded_columns()


def test_the_recorded_campaign_still_parses_under_the_new_schema() -> None:
    """504 rows were written before the column was renamed."""
    path = paths.runs_dir() / "master_groups.csv"
    if not path.exists():
        pytest.skip("no recorded campaign in this checkout")
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows, "the campaign is empty"
    # Subset, not equality: the schema is allowed to grow, and _sync_header
    # migrates the file on the next append. What must never happen is a
    # recorded column vanishing from the schema, which would leave the
    # campaign holding data no reader knows how to name.
    assert set(rows[0]) <= set(GROUP_COLUMNS), set(rows[0]) - set(GROUP_COLUMNS)
    signatures = {r["features"] for r in rows if r["features"]}
    assert "vf:0,s:0,fl:0" in signatures  # the ablation's baseline rung


def test_a_strategy_that_combines_its_jobs_differently_overrides_aggregate() -> None:
    """The framework hands the group row to ``aggregate``; overriding it is
    the whole of what a strategy does to combine its jobs another way."""
    from fugue.strategies.sequential import SequentialStrategy

    class Medians(SequentialStrategy):
        def aggregate(self, results, **kwargs):
            row = super().aggregate(results, **kwargs)
            return {**row, "T_group": 42.0}

    row = Medians().aggregate(
        [], T_group=1.0, K=0, gpu_group={}, units=None, workers=0, group_id="g"
    )
    assert row["T_group"] == 42.0
    assert row["group_id"]
