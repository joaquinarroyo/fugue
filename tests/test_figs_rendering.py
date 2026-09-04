"""The figures, actually drawn.

Nothing in this suite rendered one until a review found four bars of visibly
different length printing the same number in a shipped figure, and every check
that would have caught it was a check nobody had written: the value labels are
the only numeric channel of the small-multiple grids, the file inventory is
what a thesis ``\\includegraphics`` depends on, and the page width is the
package's one hard layout invariant (``AGENTS.md``, "Figure size").

The frames are tiny and synthetic on purpose. What is under test is the
drawing code, not the campaign, and a fixture that has to be regenerated with
the results is a fixture that rots.
"""

from __future__ import annotations

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from fugue.figs.plotter import (  # noqa: E402
    FIG_WIDTH_IN,
    compact_number,
    metric_panels,
    tick_number,
)

# ── The number at the tip of the bar ─────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # Three significant figures at every magnitude, which is what the
        # panels need: the label is the only number they carry.
        (1667.2, "1.67k"),
        (1687.7, "1.69k"),
        (1739.9, "1.74k"),
        (10545.0, "10.5k"),
        (305902.0, "306k"),
        (526.0, "526"),
        (7.99, "7.99"),
        (61.8, "61.8"),
        # Rounding carries across the unit boundaries. Each of these printed
        # the unit below with a mantissa that had already reached the next one.
        (999_999.0, "1.0M"),
        (999.6, "1.00k"),
        (99.96, "100"),
        (9.996, "10.0"),
        # Sign is carried, not swallowed.
        (-305902.0, "-306k"),
    ],
)
def test_compact_number_keeps_three_significant_figures(value, expected) -> None:
    assert compact_number(value) == expected


def test_values_that_differ_get_labels_that_differ() -> None:
    """The E13 panel of the HPO throughput grid, which shipped as four "1.7k"."""
    measured = [1667.2, 1687.7, 1739.9, 2060.0]
    assert len({compact_number(v) for v in measured}) == len(measured)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, "0"),
        (2000.0, "2k"),
        (100_000.0, "100k"),
        (999_999.0, "1M"),
        # Below ten the sibling returns two decimals, so stripping the literal
        # ".0" never fired and an axis read `0  6.00  12  18`.
        (6.0, "6"),
        (12.0, "12"),
        (2.5, "2.5"),
        (1667.2, "1.67k"),
    ],
)
def test_tick_number_strips_trailing_zeros(value, expected) -> None:
    assert tick_number(value) == expected


# ── The grid itself ──────────────────────────────────────────────────────────

SERIES = ["seq", "mp", "ray"]
COLORS = {"seq": "#4C72B0", "mp": "#55A868", "ray": "#C44E52"}


def _agg(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"exp_id": e, "series_key": s, "mean": m, "std": 0.0} for e, s, m in rows]
    )


def _grid(n_exps: int, series=SERIES) -> pd.DataFrame:
    return _agg(
        [
            (f"E{i:02d}", s, 100.0 * (i + 1) + 10 * j)
            for i in range(1, n_exps + 1)
            for j, s in enumerate(series)
        ]
    )


@pytest.mark.parametrize("n_exps", [1, 4, 6, 11])
def test_grid_stays_within_the_page_width(n_exps) -> None:
    """The package's one hard layout invariant, unguarded until now."""
    fig = metric_panels(_grid(n_exps), _exps(n_exps), SERIES, COLORS, "metric")
    assert fig is not None
    assert fig.get_size_inches()[0] == pytest.approx(FIG_WIDTH_IN)


def test_grid_height_is_bounded() -> None:
    """Two of these stack as a compile/no-compile pair inside a 9.5 in block."""
    series = [f"s{i}" for i in range(7)]
    colors = dict.fromkeys(series, "#888888")
    fig = metric_panels(_grid(9, series), _exps(9), series, colors, "metric")
    assert fig is not None
    assert fig.get_size_inches()[1] * 2 < 9.5


def _exps(n: int) -> list[str]:
    return [f"E{i:02d}" for i in range(1, n + 1)]


def test_a_series_missing_from_one_experiment_keeps_its_slot() -> None:
    """Rows have to mean the same thing in every panel: the key names them once."""
    df = _grid(2)
    df = df[~((df["exp_id"] == "E01") & (df["series_key"] == "mp"))]
    fig = metric_panels(df, _exps(2), SERIES, COLORS, "metric")
    assert fig is not None
    drawn = [ax for ax in fig.axes if ax.get_title()]
    assert {ax.get_title() for ax in drawn} == {"E01", "E02"}
    for ax in drawn:
        assert ax.get_ylim() == (len(SERIES) - 0.5, -0.5)


def test_a_panel_with_nothing_to_draw_is_switched_off() -> None:
    df = _agg([("E01", "seq", float("nan")), ("E02", "seq", 5.0)])
    fig = metric_panels(df, ["E01", "E02"], ["seq"], COLORS, "metric")
    assert fig is not None
    assert [ax.get_title() for ax in fig.axes if ax.axison] == ["E02"]


def test_nothing_to_draw_at_all_returns_none() -> None:
    """The callers print a skip line; they must not be handed a blank figure."""
    assert metric_panels(_grid(2), [], SERIES, COLORS, "metric") is None
    assert metric_panels(_grid(2), _exps(2), [], COLORS, "metric") is None


def test_every_bar_starts_at_zero() -> None:
    """The reason these are small multiples rather than one shared log axis."""
    fig = metric_panels(_grid(4), _exps(4), SERIES, COLORS, "metric")
    assert fig is not None
    for ax in (a for a in fig.axes if a.get_title()):
        assert ax.get_xlim()[0] == 0
        assert ax.get_xscale() == "linear"
