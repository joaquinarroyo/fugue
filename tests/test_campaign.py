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

from fugue.core import campaign
from fugue.core.campaign import Cell, parse_selection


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


def test_ray_gets_no_scheduler_where_there_are_no_trials(monkeypatch) -> None:
    """Ray records a scheduler only for trials. Handing an ensemble cell "fifo"
    made resume compare it with rows that hold nothing, so every ``--passes N``
    re-ran all N passes; and two schedulers ran one configuration twice."""
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["E01", "E12"])
    cells = campaign.expand(_args(executor=["ray"], scheduler=["fifo", "asha"]))
    assert [(c.exp, c.scheduler) for c in cells] == [
        ("E01", ""),
        ("E12", "fifo"),
        ("E12", "asha"),
    ]
    assert "--scheduler" not in cells[0].argv([])


def test_resume_counts_ray_rows_of_experiments_without_trials(tmp_path) -> None:
    path = _write_groups(
        tmp_path,
        [
            {
                "exp_id": "E01",
                "executor": "ray",
                "compile": "False",
                "scheduler": "",
                "timestamp": "20260812_130000",
                "features": "",
            }
        ],
    )
    assert campaign.done_count(Cell("E01", "ray", False, ""), "", path) == 1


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
    fields = [
        "exp_id",
        "executor",
        "compile",
        "compile_mode",
        "drop_last",
        "scheduler",
        "timestamp",
        "features",
    ]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        # Rows written under the current rule unless a test says otherwise.
        writer.writerows([{"drop_last": "True", **row} for row in rows])
    return path


def test_done_count_separates_the_last_batch_rule(tmp_path) -> None:
    """Rows from before the column ran under another rule and never count."""
    row = {
        "exp_id": "E01",
        "executor": "seq",
        "compile": "False",
        "scheduler": "",
        "timestamp": "20261201_120000",
        "features": "",
    }
    path = _write_groups(
        tmp_path,
        [{**row, "drop_last": ""}, {**row, "drop_last": "False"}],
    )
    assert campaign.done_count(Cell("E01", "seq", False), "", path) == 0
    assert (
        campaign.done_count(Cell("E01", "seq", False, drop_last=False), "", path) == 1
    )


def test_done_count_reads_quoted_feature_signatures(tmp_path) -> None:
    """``features`` contains commas; splitting on them shifts every column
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
                "features": "vf:1,s:1,fl:0",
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
                "compile_mode": "reduce-overhead",
                "scheduler": "",
                "timestamp": "20260101_000000",
                "features": "",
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
                "features": "",
            }
        ],
    )
    assert campaign.done_count(Cell("E12", "ray", False, "asha"), "", path) == 1
    assert campaign.done_count(Cell("E12", "ray", False, "fifo"), "", path) == 0


def test_done_count_separates_compile_modes(tmp_path) -> None:
    """A compiled run only counts for a cell that compiles the same way. Rows
    from before the column carry no mode and count for no compiled cell: the
    2026 campaign compiled seq/MPS/Ray with ``default``, and resuming a
    ``reduce-overhead`` relaunch over them would skip every run it exists for."""
    row = {
        "exp_id": "E06",
        "executor": "mp",
        "compile": "True",
        "scheduler": "",
        "timestamp": "20260812_130000",
        "features": "",
    }
    path = _write_groups(
        tmp_path,
        [
            {**row, "compile_mode": "default"},
            {**row, "compile_mode": ""},
            {**row, "compile_mode": "reduce-overhead"},
        ],
    )
    assert campaign.done_count(Cell("E06", "mp", True), "", path) == 1
    assert (
        campaign.done_count(Cell("E06", "mp", True, compile_mode="default"), "", path)
        == 1
    )


def test_uncompiled_cells_still_count_rows_from_before_the_column(tmp_path) -> None:
    """An uncompiled run has no mode, then and now: adding the column must not
    make resume re-run the whole uncompiled campaign."""
    path = _write_groups(
        tmp_path,
        [
            {
                "exp_id": "E01",
                "executor": "seq",
                "compile": "False",
                "scheduler": "",
                "timestamp": "20260812_130000",
                "features": "",
            }
        ],
    )
    assert campaign.done_count(Cell("E01", "seq", False), "", path) == 1


def test_expand_gives_every_cell_the_requested_compile_mode() -> None:
    cells = campaign.expand(
        _args(executor=["seq", "mp"], compile="both", compile_mode="default")
    )
    assert {c.compile_mode for c in cells} == {"default"}


def test_resume_counts_a_compiled_unified_model_row(tmp_path) -> None:
    """A compiled run turns streams off and records s:0. The cell looked for the
    s:1 of its flags, never matched, and every pass re-ran all the earlier ones."""
    from fugue.core.parser import build_parser

    cell = campaign.expand(
        build_parser().parse_args(
            ["--exp", "E10", "--exec", "unified_model", "--compile"]
        )
    )[0]
    assert cell.features_csv == "vf:1,s:0,fl:1"
    path = _write_groups(
        tmp_path,
        [
            {
                "exp_id": "E10",
                "executor": "unified_model",
                "compile": "True",
                "compile_mode": "reduce-overhead",
                "scheduler": "",
                "timestamp": "20261130_120000",
                "features": "vf:1,s:0,fl:1",
            }
        ],
    )
    assert campaign.done_count(cell, "", path) == 1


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
                "features": "vf:1,s:1,fl:1",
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


def test_resume_stops_when_the_card_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Another card's rows counted as done, and the cells were skipped."""
    from fugue.core import campaign

    monkeypatch.setattr(campaign, "_current_gpu_name", lambda gpu_index: None)
    cell = campaign.Cell(exp="E01", executor="seq", compile=False)
    matrix = campaign.Matrix(cells=[cell], resume=True)
    assert campaign.run_matrix(matrix) == 2
    assert "--resume" in capsys.readouterr().err
