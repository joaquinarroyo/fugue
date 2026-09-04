"""Tests for core.cli argparse contract.

Verifies that the CLI accepts/rejects flag combinations as expected without
actually launching an experiment.
"""

from __future__ import annotations

import pytest

from fugue.core.parser import build_parser


def test_minimal_invocation_parses() -> None:
    args = build_parser().parse_args(["--exp", "E01"])
    assert args.exp == ["E01"]
    assert args.executor == ["seq"]  # default
    assert args.compile == "off"  # default
    # No default here: which scheduler to use when none is named belongs
    # to the executor, and most executors have none at all.
    assert args.scheduler is None
    assert args.seed == 42
    assert args.gpu == 0
    assert args.passes == 1


def test_selectors_take_several_values() -> None:
    args = build_parser().parse_args(
        [
            "--exp",
            "E01",
            "E03:E05",
            "--exec",
            "seq",
            "mp",
            "--scheduler",
            "fifo",
            "asha",
        ]
    )
    assert args.exp == ["E01", "E03:E05"]
    assert args.executor == ["seq", "mp"]
    assert args.scheduler == ["fifo", "asha"]


def test_executor_choices_accepted() -> None:
    for exec_name in ("seq", "mp", "ray", "unified_model"):
        args = build_parser().parse_args(["--exp", "E01", "--exec", exec_name])
        assert args.executor == [exec_name]


def test_invalid_executor_rejected() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--exp", "E01", "--exec", "bogus"])


def test_scheduler_choices_accepted() -> None:
    for sched in ("fifo", "asha", "median", "hyperband"):
        args = build_parser().parse_args(
            ["--exp", "E12", "--exec", "ray", "--scheduler", sched]
        )
        assert args.scheduler == [sched]


def test_invalid_scheduler_rejected() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--exp", "E12", "--scheduler", "lottery"])


def test_compile_is_off_on_or_both() -> None:
    parse = build_parser().parse_args
    assert parse(["--exp", "E01"]).compile == "off"
    assert parse(["--exp", "E01", "--compile"]).compile == "on"
    assert parse(["--exp", "E01", "--compile", "both"]).compile == "both"
    with pytest.raises(SystemExit):
        parse(["--exp", "E01", "--compile", "maybe"])


def test_unified_model_baseline_flag() -> None:
    args = build_parser().parse_args(["--exp", "E12", "--unified-model-baseline"])
    assert args.unified_model_baseline is True


def test_enable_flags_default_to_none_so_master_switch_can_resolve() -> None:
    args = build_parser().parse_args(["--exp", "E12"])
    # All enable-* flags default to None (sentinel for "user did not pass it")
    assert args.enable_streams is None
    assert args.enable_fused_loss is None
    assert args.enable_vectorized_fwd is None


def test_enable_flag_explicit_overrides() -> None:
    args = build_parser().parse_args(
        [
            "--exp",
            "E12",
            "--unified-model-baseline",
            "--enable-streams",
            "--no-enable-fused-loss",
        ]
    )
    assert args.enable_streams is True
    assert args.enable_fused_loss is False


def test_no_save_results_is_a_flag() -> None:
    args = build_parser().parse_args(["--exp", "E01", "--no-save-results"])
    assert args.no_save_results is True


def test_seed_and_split_seed_independent() -> None:
    args = build_parser().parse_args(
        ["--exp", "E01", "--seed", "7", "--split-seed", "99"]
    )
    assert args.seed == 7
    assert args.split_seed == 99


def test_a_run_needs_an_experiment_named_or_described() -> None:
    """Listing and validating are their own sub-commands, so `fugue run` with
    neither --exp nor a description has nothing to do."""
    from fugue.core.parser import run

    with pytest.raises(SystemExit, match="--exp"):
        run([])


def test_naming_and_describing_an_experiment_at_once_is_refused() -> None:
    from fugue.core.parser import run

    with pytest.raises(SystemExit, match="pick one or the other"):
        run(["--exp", "E01", "--model", "mlp", "--dataset", "cal_housing"])


def test_a_reversed_range_is_refused_not_crashed() -> None:
    """`known[4:2]` is empty, and indexing cells[0] on that raised IndexError."""
    from fugue.core.parser import run

    with pytest.raises(SystemExit, match="selected no experiments"):
        run(["--exp", "E05:E02"])


def test_since_without_resume_is_refused() -> None:
    from fugue.core.parser import run

    with pytest.raises(SystemExit, match="--since only means something"):
        run(["--exp", "E01", "--since", "20260812_120000"])


def test_feature_flags_travel_to_the_child_cells() -> None:
    """A matrix spawns a process per cell; without forwarding these, a run of
    --unified-model-baseline silently trains with every extension on."""
    from fugue.core.cli import _feature_argv

    args = build_parser().parse_args(
        [
            "--exp",
            "E01",
            "--unified-model-baseline",
            "--enable-streams",
            "--no-enable-fused-loss",
        ]
    )
    assert _feature_argv(args) == [
        "--unified-model-baseline",
        "--enable-streams",
        "--no-enable-fused-loss",
    ]


def test_counts_must_be_positive() -> None:
    parse = build_parser().parse_args
    for flag in ("--max-parallel", "--passes", "--retries"):
        with pytest.raises(SystemExit):
            parse(["--exp", "E01", flag, "0"])


def test_listing_survives_an_experiment_that_sweeps_its_hyperparameters(
    monkeypatch, capsys
) -> None:
    """`fugue list` indexed batch_size directly, so it died on the first HPO
    experiment that declares it only in the search space — and printed nothing
    about any experiment after it."""
    from fugue.core.cli import ExperimentRunner
    from fugue.helpers.registries import Registries

    monkeypatch.setitem(
        Registries.RUNS,
        "Z01",
        {
            "type": "hpo",
            "model": "mlp",
            "dataset": "cal_housing",
            "epochs": 3,
            "search_space": {"lr": [0.1, 0.01], "batch_size": [32, 64]},
        },
    )
    ExperimentRunner.list_experiments()

    out = capsys.readouterr().out
    assert "Z01" in out
    assert "lr=0.1|0.01" in out
    assert "epochs=3" in out


def test_listing_survives_an_experiment_that_names_no_single_model(
    monkeypatch, capsys
) -> None:
    """The other half of the same crash: a plugin workload need not carry a
    ``model`` or a ``dataset`` at all, and indexing them ended the listing at
    that experiment."""
    from fugue.core.cli import ExperimentRunner
    from fugue.helpers.registries import Registries

    monkeypatch.setitem(Registries.RUNS, "Z02", {"type": "my_workload", "epochs": 1})
    monkeypatch.setitem(
        Registries.RUNS, "Z03", {"type": "ensemble", "model": "mlp", "dataset": "mnist"}
    )
    ExperimentRunner.list_experiments()

    out = capsys.readouterr().out
    assert "Z02" in out
    assert "Z03" in out  # the listing did not stop at the incomplete one
