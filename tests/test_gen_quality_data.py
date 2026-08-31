"""Tests for the data half of figs.gen_quality.

This figure carries a specific claim: the accuracy gap between strategies is
smaller than the gap sequential shows against itself. That rests on two
choices — best trial for HPO, mean for ensemble/CV, and deltas measured per
run rather than per job — which are exactly the kind of thing a refactor
flattens without anything failing.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fugue.figs.gen_quality import _csv_metrics, collect, deltas


def _groups(mode: str = "ensemble") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "group_id": ["g1", "g2"],
            "exp_id": ["E01", "E01"],
            "executor": ["seq", "mp"],
            "mode": [mode, mode],
            "timestamp": ["t1", "t2"],
        }
    )


def _individual() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "group_id": ["g1", "g1", "g2", "g2"],
            "final_val_acc": [0.80, 0.90, 0.70, 0.60],
            "final_val_loss": [0.30, 0.10, 0.50, 0.40],
        }
    )


# ── Reading metrics out of the results file ──────────────────────────────────


def test_metrics_come_from_the_master_csv() -> None:
    accs, losses = _csv_metrics(_individual(), "g1")
    assert accs == pytest.approx([0.80, 0.90])
    assert losses == pytest.approx([0.30, 0.10])


def test_unknown_group_yields_nothing() -> None:
    assert _csv_metrics(_individual(), "nope") == ([], [])


@pytest.mark.parametrize("frame", [pd.DataFrame(), pd.DataFrame({"group_id": ["g1"]})])
def test_missing_accuracy_column_yields_nothing(frame: pd.DataFrame) -> None:
    """A results file written before the column existed must not crash the plot."""
    assert _csv_metrics(frame, "g1") == ([], [])


def test_nan_accuracies_are_dropped_not_counted_as_zero() -> None:
    ind = pd.DataFrame(
        {
            "group_id": ["g1", "g1"],
            "final_val_acc": [0.9, None],
            "final_val_loss": [0.1, None],
        }
    )
    accs, _ = _csv_metrics(ind, "g1")
    assert accs == pytest.approx([0.9])


# ── Aggregation per run ──────────────────────────────────────────────────────


def test_ensemble_runs_average_their_jobs() -> None:
    """Every member is part of the answer, so the mean is what matters."""
    out = collect(_groups("ensemble"), _individual())
    seq = out[out.executor == "seq"].iloc[0]
    assert seq["acc"] == pytest.approx(0.85)  # mean of 0.80 and 0.90


def test_hpo_runs_keep_the_best_trial() -> None:
    """In HPO the answer is the best configuration found; averaging would
    reward a search that never explores."""
    out = collect(_groups("hpo"), _individual())
    seq = out[out.executor == "seq"].iloc[0]
    assert seq["acc"] == pytest.approx(0.90)  # max, not mean


def test_hpo_loss_is_the_minimum() -> None:
    out = collect(_groups("hpo"), _individual())
    seq = out[out.executor == "seq"].iloc[0]
    assert seq["loss"] == pytest.approx(0.10)


def test_groups_without_metrics_are_skipped() -> None:
    out = collect(_groups(), pd.DataFrame())
    assert out.empty


# ── Deltas against the sequential baseline ───────────────────────────────────


def _scores(seq_vals: list[float], mp_vals: list[float]) -> pd.DataFrame:
    rows = [
        {"exp_id": "E01", "executor": "seq", "mode": "ensemble", "acc": v, "loss": 0.0}
        for v in seq_vals
    ]
    rows += [
        {"exp_id": "E01", "executor": "mp", "mode": "ensemble", "acc": v, "loss": 0.0}
        for v in mp_vals
    ]
    return pd.DataFrame(rows)


def test_absolute_delta_is_in_percentage_points() -> None:
    out = deltas(_scores([0.80, 0.82], [0.79]), "acc", relative=False)
    mp = out[out.executor == "mp"].iloc[0]
    # baseline 0.81; 0.79 - 0.81 = -0.02 -> -2 pp
    assert mp["vals"] == pytest.approx([-2.0])


def test_relative_delta_is_a_percentage_of_the_baseline() -> None:
    out = deltas(_scores([0.50, 0.50], [0.55]), "acc", relative=True)
    mp = out[out.executor == "mp"].iloc[0]
    assert mp["vals"] == pytest.approx([10.0])


def test_the_baseline_keeps_its_own_spread() -> None:
    """The band is built from sequential's run-to-run deltas, so seq must
    appear in the table with one value per repetition."""
    out = deltas(_scores([0.80, 0.82], [0.79]), "acc", relative=False)
    seq = out[out.executor == "seq"].iloc[0]
    assert len(seq["vals"]) == 2
    assert sum(seq["vals"]) == pytest.approx(0.0)  # symmetric around the mean


def test_an_experiment_with_a_single_baseline_run_is_skipped() -> None:
    """With one point there is no run-to-run spread, so there is no band and
    the comparison would have nothing to be judged against."""
    out = deltas(_scores([0.80], [0.79]), "acc", relative=False)
    assert out.empty


def test_executors_with_no_runs_are_absent() -> None:
    out = deltas(_scores([0.80, 0.82], []), "acc", relative=False)
    assert "mp" not in set(out["executor"])
