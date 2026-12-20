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
from fugue.core.campaign import parse_selection
from fugue.core.options import RunOptions


def _args(**kwargs) -> argparse.Namespace:
    base = {
        "exp": ["exp01"],
        "executor": ["seq"],
        "compile": "off",
        "scheduler": ["fifo"],
        "features": None,
    }
    return argparse.Namespace(**{**base, **kwargs})


def _cell(
    exp: str, executor: str, compile: bool = False, scheduler: str = "", **kw
) -> RunOptions:
    return RunOptions(
        exp=exp, executor=executor, compile=compile, scheduler=scheduler, **kw
    )


KNOWN = ["demo-ensemble", "exp01", "exp02", "lab/run-3", "exp05"]


def test_selection_accepts_ids_lists_ranges_and_all() -> None:
    assert parse_selection(["exp01"], KNOWN) == ["exp01"]
    assert parse_selection(["lab/run-3"], KNOWN) == ["lab/run-3"]
    assert parse_selection(["exp01:lab/run-3"], KNOWN) == [
        "exp01",
        "exp02",
        "lab/run-3",
    ]
    assert parse_selection(["exp02:"], KNOWN) == ["exp02", "lab/run-3", "exp05"]
    assert parse_selection([":exp01"], KNOWN) == ["demo-ensemble", "exp01"]
    assert parse_selection(["exp01,exp05"], KNOWN) == ["exp01", "exp05"]
    assert parse_selection(["all"], KNOWN) == KNOWN
    assert parse_selection([], KNOWN) == KNOWN


def test_selection_deduplicates_but_keeps_order() -> None:
    assert parse_selection(["exp02", "exp01:exp02"], KNOWN) == ["exp02", "exp01"]


def test_selection_takes_ids_exactly() -> None:
    """No shortcut turns a number into ``E`` + two digits, and case counts: an
    id is whatever string the experiment was registered under."""
    for token in ("1", "e01", "Demo-Ensemble"):
        with pytest.raises(SystemExit, match="unknown experiment"):
            parse_selection([token], KNOWN)


def test_selection_rejects_what_the_registry_does_not_have() -> None:
    with pytest.raises(SystemExit, match="unknown experiment 'exp99'"):
        parse_selection(["exp99"], KNOWN)


def test_expand_is_the_product_of_the_selectors(monkeypatch) -> None:
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["exp01", "exp02"])
    cells = campaign.expand(_args(executor=["seq", "mp"], compile="both"))
    assert len(cells) == 2 * 2 * 2
    assert {(c.exp, c.executor, c.compile) for c in cells} == {
        (exp, ex, comp)
        for exp in ("exp01", "exp02")
        for ex in ("seq", "mp")
        for comp in (False, True)
    }


def test_schedulers_only_expand_for_ray(monkeypatch) -> None:
    """Sweeping schedulers over seq would run the same configuration twice."""
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["exp12"])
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
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["exp01", "exp12"])
    cells = campaign.expand(_args(executor=["ray"], scheduler=["fifo", "asha"]))
    assert [(c.exp, c.scheduler) for c in cells] == [
        ("exp01", ""),
        ("exp12", "fifo"),
        ("exp12", "asha"),
    ]
    assert "--scheduler" not in cells[0].argv()


def test_resume_counts_ray_rows_of_experiments_without_trials(tmp_path) -> None:
    path = _write_groups(
        tmp_path,
        [
            {
                "exp_id": "exp01",
                "executor": "ray",
                "compile": "False",
                "scheduler": "",
                "timestamp": "20260812_130000",
                "features": "",
            }
        ],
    )
    assert campaign.done_count(_cell("exp01", "ray", False, ""), "", path) == 1


def test_the_six_ablation_configs_are_explicit_feature_values(monkeypatch) -> None:
    """The ladder is no longer a named sweep: it is the values one asks for.
    Uncompiled and compiled are the compile axis, and a compiled cell whose
    streams setting only differs from another's runs once (streams are off
    whenever a run compiles)."""
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["exp16"])
    plain = campaign.expand(
        _args(
            executor=["unified_model"],
            features=[
                "vf:0,s:0,fl:0",
                "vf:1,s:0,fl:0",
                "vf:1,s:1,fl:0",
                "vf:1,s:1,fl:1",
            ],
        )
    )
    compiled = campaign.expand(
        _args(
            executor=["unified_model"],
            compile="on",
            features=["vf:1,s:0,fl:0", "vf:1,s:1,fl:0", "vf:1,s:0,fl:1"],
        )
    )
    assert [(c.compile, c.features_csv) for c in plain + compiled] == [
        (False, "vf:0,s:0,fl:0"),
        (False, "vf:1,s:0,fl:0"),
        (False, "vf:1,s:1,fl:0"),
        (False, "vf:1,s:1,fl:1"),
        (True, "vf:1,s:0,fl:0"),
        (True, "vf:1,s:0,fl:1"),
    ]


def test_features_do_not_multiply_a_strategy_without_them(monkeypatch) -> None:
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["exp16"])
    cells = campaign.expand(
        _args(executor=["mp", "unified_model"], features=["fl:0", "fl:1"])
    )
    assert [(c.executor, c.features_csv) for c in cells] == [
        ("mp", ""),
        ("unified_model", "vf:1,s:1,fl:0"),
        ("unified_model", "vf:1,s:1,fl:1"),
    ]


def test_cell_argv_carries_its_configuration() -> None:
    cell = _cell(
        "exp16", "unified_model", True, features={"vf": True, "fl": True}, seed=7
    )
    argv = cell.argv()
    assert argv[:4] == ["--exp", "exp16", "--exec", "unified_model"]
    assert "--compile" in argv
    assert argv[argv.index("--features") + 1] == "vf:1,fl:1"
    assert argv[argv.index("--seed") + 1] == "7"


def test_cell_argv_leaves_defaults_to_the_child() -> None:
    assert _cell("exp01", "seq").argv() == ["--exp", "exp01", "--exec", "seq"]


def test_ray_cells_pass_their_scheduler_and_others_do_not() -> None:
    assert "--scheduler" in _cell("exp12", "ray", False, "asha").argv()
    assert "--scheduler" not in _cell("exp12", "mp", False, "asha").argv()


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
        "exp_id": "exp01",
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
    assert campaign.done_count(_cell("exp01", "seq", False), "", path) == 0
    assert (
        campaign.done_count(
            _cell("exp01", "seq", False, keep_last_batch=True), "", path
        )
        == 1
    )


def test_done_count_reads_quoted_feature_signatures(tmp_path) -> None:
    """``features`` contains commas; splitting on them shifts every column
    after it, which is how resume silently stopped skipping anything."""
    path = _write_groups(
        tmp_path,
        [
            {
                "exp_id": "exp16",
                "executor": "unified_model",
                "compile": "False",
                "scheduler": "",
                "timestamp": "20260812_130000",
                "features": "vf:1,s:1,fl:0",
            }
        ],
    )
    cell = _cell("exp16", "unified_model", False, "fifo", features={"fl": False})
    assert campaign.done_count(cell, "", path) == 1


def test_done_count_respects_the_cutoff(tmp_path) -> None:
    path = _write_groups(
        tmp_path,
        [
            {
                "exp_id": "exp01",
                "executor": "mp",
                "compile": "True",
                "compile_mode": "default",
                "scheduler": "",
                "timestamp": "20260101_000000",
                "features": "",
            }
        ],
    )
    cell = _cell("exp01", "mp", True)
    assert campaign.done_count(cell, "", path) == 1
    assert campaign.done_count(cell, "20260812_120000", path) == 0


def test_done_count_separates_ray_schedulers(tmp_path) -> None:
    path = _write_groups(
        tmp_path,
        [
            {
                "exp_id": "exp12",
                "executor": "ray",
                "compile": "False",
                "scheduler": "asha",
                "timestamp": "20260812_130000",
                "features": "",
            }
        ],
    )
    assert campaign.done_count(_cell("exp12", "ray", False, "asha"), "", path) == 1
    assert campaign.done_count(_cell("exp12", "ray", False, "fifo"), "", path) == 0


def test_done_count_separates_compile_modes(tmp_path) -> None:
    """A compiled run only counts for a cell that compiles the same way. Rows
    from before the column carry no mode and count for no compiled cell: the
    2026 campaign compiled seq/MPS/Ray with ``default``, and resuming a
    ``reduce-overhead`` relaunch over them would skip every run it exists for."""
    row = {
        "exp_id": "exp06",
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
    assert campaign.done_count(_cell("exp06", "mp", True), "", path) == 1
    assert (
        campaign.done_count(
            _cell("exp06", "mp", True, compile_mode="default"), "", path
        )
        == 1
    )


def test_uncompiled_cells_still_count_rows_from_before_the_column(tmp_path) -> None:
    """An uncompiled run has no mode, then and now: adding the column must not
    make resume re-run the whole uncompiled campaign."""
    path = _write_groups(
        tmp_path,
        [
            {
                "exp_id": "exp01",
                "executor": "seq",
                "compile": "False",
                "scheduler": "",
                "timestamp": "20260812_130000",
                "features": "",
            }
        ],
    )
    assert campaign.done_count(_cell("exp01", "seq", False), "", path) == 1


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
            ["--exp", "exp10", "--exec", "unified_model", "--compile"]
        )
    )[0]
    assert cell.features_csv == "vf:1,s:0,fl:1"
    path = _write_groups(
        tmp_path,
        [
            {
                "exp_id": "exp10",
                "executor": "unified_model",
                "compile": "True",
                "compile_mode": "default",
                "scheduler": "",
                "timestamp": "20261130_120000",
                "features": "vf:1,s:0,fl:1",
            }
        ],
    )
    assert campaign.done_count(cell, "", path) == 1


def test_done_count_survives_a_missing_csv(tmp_path) -> None:
    assert (
        campaign.done_count(_cell("exp01", "seq", False), "", tmp_path / "nope.csv")
        == 0
    )


def test_resume_matches_the_signature_a_plain_run_will_write(tmp_path) -> None:
    """Every unified-model run records a feature signature, ablation or not. A
    cell that compares against an empty one never matches, so an interrupted
    campaign re-runs everything and duplicates the rows."""
    path = _write_groups(
        tmp_path,
        [
            {
                "exp_id": "exp01",
                "executor": "unified_model",
                "compile": "False",
                "scheduler": "",
                "timestamp": "20260812_130000",
                "features": "vf:1,s:1,fl:1",
            }
        ],
    )
    plain = _cell("exp01", "unified_model", False)
    assert campaign.done_count(plain, "", path) == 1

    baseline = _cell(
        "exp01", "unified_model", False, features={"vf": False, "s": False, "fl": False}
    )
    assert campaign.done_count(baseline, "", path) == 0


def test_expand_stamps_the_signature_only_where_it_is_recorded(monkeypatch) -> None:
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["exp01"])
    cells = campaign.expand(_args(executor=["seq", "unified_model"], features=["s:0"]))
    # Derived from the switches rather than handed in: seq records nothing, and
    # the unified model records what this invocation actually asks for.
    assert [c.features_csv for c in cells] == ["", "vf:1,s:0,fl:1"]


def test_resume_stops_when_the_card_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Another card's rows counted as done, and the cells were skipped."""
    from fugue.core import campaign

    monkeypatch.setattr(campaign, "_current_gpu_name", lambda gpu_index: None)
    cell = RunOptions(exp="exp01", executor="seq")
    matrix = campaign.Matrix(cells=[cell], resume=True)
    assert campaign.run_matrix(matrix) == 2
    assert "--resume" in capsys.readouterr().err
