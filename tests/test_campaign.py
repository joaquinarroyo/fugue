"""Tests for the experiment matrix behind ``fugue run``.

The six ``scripts/run_*.sh`` this replaced were untested by construction. The
parts worth testing are the ones that were bugs there: the selection parser,
which combinations expand into cells (a scheduler sweep must not duplicate
non-Ray runs), and the resume counter, whose CSV parsing silently never matched
and made resume a no-op for a whole campaign.
"""

from __future__ import annotations

import argparse

import pytest

from core import campaign
from core.campaign import Cell, parse_selection


def _args(**kwargs) -> argparse.Namespace:
    base = {
        "exp": ["E01"],
        "executor": ["seq"],
        "compile": "off",
        "scheduler": ["fifo"],
        "sweep": "",
    }
    return argparse.Namespace(**{**base, **kwargs})


KNOWN = ["E01", "E02", "E03", "E04", "E05"]


def test_selection_accepts_ids_numbers_ranges_and_all() -> None:
    assert parse_selection(["E01"], KNOWN) == ["E01"]
    assert parse_selection(["3"], KNOWN) == ["E03"]
    assert parse_selection(["E02:E04"], KNOWN) == ["E02", "E03", "E04"]
    assert parse_selection(["3:"], KNOWN) == ["E03", "E04", "E05"]
    assert parse_selection([":2"], KNOWN) == ["E01", "E02"]
    assert parse_selection(["1,4,5"], KNOWN) == ["E01", "E04", "E05"]
    assert parse_selection(["all"], KNOWN) == KNOWN
    assert parse_selection([], KNOWN) == KNOWN


def test_selection_deduplicates_but_keeps_order() -> None:
    assert parse_selection(["E03", "E01:E03"], KNOWN) == ["E03", "E01", "E02"]


def test_selection_rejects_what_the_registry_does_not_have() -> None:
    with pytest.raises(SystemExit, match="unknown experiment E99"):
        parse_selection(["E99"], KNOWN)
    with pytest.raises(SystemExit, match="cannot read experiment"):
        parse_selection(["ensemble"], KNOWN)


def test_expand_is_the_product_of_the_selectors(monkeypatch) -> None:
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["E01", "E02"])
    cells = campaign.expand(_args(executor=["seq", "mp"], compile="both"))
    assert len(cells) == 2 * 2 * 2
    assert {(c.exp, c.executor, c.compile) for c in cells} == {
        (exp, ex, comp)
        for exp in ("E01", "E02")
        for ex in ("seq", "mp")
        for comp in (False, True)
    }


def test_schedulers_only_expand_for_ray(monkeypatch) -> None:
    """Sweeping schedulers over seq would run the same configuration twice."""
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["E12"])
    cells = campaign.expand(_args(executor=["seq", "ray"], scheduler=["fifo", "asha"]))
    # seq records no scheduler at all — which is what every seq/mp/unified row
    # in the master CSV already holds. Handing it "fifo" was a literal from the
    # one executor that happens to schedule.
    assert [(c.executor, c.scheduler) for c in cells] == [
        ("seq", ""),
        ("ray", "fifo"),
        ("ray", "asha"),
    ]


def test_ablation_expands_the_six_configs(monkeypatch) -> None:
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["E16"])
    cells = campaign.expand(_args(executor=["unified_model"], sweep="ablation"))
    assert len(cells) == 6
    assert [c.features_csv for c in cells] == [
        "vf:0,s:0,fl:0",
        "vf:1,s:0,fl:0",
        "vf:1,s:1,fl:0",
        "vf:1,s:1,fl:1",
        "vf:1,s:0,fl:0",
        "vf:1,s:0,fl:1",
    ]
    assert [c.compile for c in cells] == [False, False, False, False, True, True]


def test_ablation_is_ignored_by_other_executors(monkeypatch) -> None:
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["E16"])
    cells = campaign.expand(_args(executor=["mp"], sweep="ablation"))
    assert len(cells) == 1
    assert cells[0].features is None


def test_cell_argv_carries_its_configuration() -> None:
    cell = Cell("E16", "unified_model", True, "fifo", ("vectorized_fwd", "fused_loss"))
    argv = cell.argv(["--seed", "42"])
    assert argv[:6] == ["--exp", "E16", "--exec", "unified_model", "--seed", "42"]
    assert "--compile" in argv
    assert "--unified-model-baseline" in argv
    assert "--enable-vectorized-fwd" in argv
    assert "--enable-fused-loss" in argv
    assert "--enable-streams" not in argv


def test_ray_cells_pass_their_scheduler_and_others_do_not() -> None:
    assert "--scheduler" in Cell("E12", "ray", False, "asha").argv([])
    assert "--scheduler" not in Cell("E12", "mp", False, "asha").argv([])


def _write_groups(tmp_path, rows: list[dict[str, str]]):
    import csv

    path = tmp_path / "master_groups.csv"
    fields = ["exp_id", "executor", "compile", "scheduler", "timestamp", "unn_features"]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_done_count_reads_quoted_feature_signatures(tmp_path) -> None:
    """``unn_features`` contains commas; splitting on them shifts every column
    after it, which is how resume silently stopped skipping anything."""
    path = _write_groups(
        tmp_path,
        [
            {
                "exp_id": "E16",
                "executor": "unified_model",
                "compile": "False",
                "scheduler": "",
                "timestamp": "20260812_130000",
                "unn_features": "vf:1,s:1,fl:0",
            }
        ],
    )
    cell = Cell("E16", "unified_model", False, "fifo", ("vectorized_fwd", "streams"))
    assert campaign.done_count(cell, "", path) == 1


def test_done_count_respects_the_cutoff(tmp_path) -> None:
    path = _write_groups(
        tmp_path,
        [
            {
                "exp_id": "E01",
                "executor": "mp",
                "compile": "True",
                "scheduler": "",
                "timestamp": "20260101_000000",
                "unn_features": "",
            }
        ],
    )
    cell = Cell("E01", "mp", True)
    assert campaign.done_count(cell, "", path) == 1
    assert campaign.done_count(cell, "20260812_120000", path) == 0


def test_done_count_separates_ray_schedulers(tmp_path) -> None:
    path = _write_groups(
        tmp_path,
        [
            {
                "exp_id": "E12",
                "executor": "ray",
                "compile": "False",
                "scheduler": "asha",
                "timestamp": "20260812_130000",
                "unn_features": "",
            }
        ],
    )
    assert campaign.done_count(Cell("E12", "ray", False, "asha"), "", path) == 1
    assert campaign.done_count(Cell("E12", "ray", False, "fifo"), "", path) == 0


def test_done_count_survives_a_missing_csv(tmp_path) -> None:
    assert (
        campaign.done_count(Cell("E01", "seq", False), "", tmp_path / "nope.csv") == 0
    )


def test_resume_matches_the_signature_a_plain_run_will_write(tmp_path) -> None:
    """Every unified-model run records a feature signature, ablation or not. A
    cell that compares against an empty one never matches, so an interrupted
    campaign re-runs everything and duplicates the rows."""
    path = _write_groups(
        tmp_path,
        [
            {
                "exp_id": "E01",
                "executor": "unified_model",
                "compile": "False",
                "scheduler": "",
                "timestamp": "20260812_130000",
                "unn_features": "vf:1,s:1,fl:1",
            }
        ],
    )
    plain = Cell("E01", "unified_model", False, signature="vf:1,s:1,fl:1")
    assert campaign.done_count(plain, "", path) == 1

    baseline = Cell("E01", "unified_model", False, signature="vf:0,s:0,fl:0")
    assert campaign.done_count(baseline, "", path) == 0


def test_expand_stamps_the_signature_only_where_it_is_recorded(monkeypatch) -> None:
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["E01"])
    cells = campaign.expand(
        _args(executor=["seq", "unified_model"], enable_streams=False)
    )
    # Derived from the flags rather than handed in: seq records nothing, and
    # the unified model records what this invocation actually asks for.
    assert [c.signature for c in cells] == ["", "vf:1,s:0,fl:1"]
