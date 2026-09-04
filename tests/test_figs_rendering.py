"""The figures, actually drawn.

Nothing in this suite rendered one until a review found four bars of visibly
different length printing the same number in a shipped figure, and every check
that would have caught it was a check nobody had written: a value label has to
distinguish the values it labels, the file inventory is what a thesis
``\\includegraphics`` depends on, and the page width is the package's one hard
layout invariant (``AGENTS.md``, "Figure size").

The frames are tiny and synthetic on purpose. What is under test is the
drawing code, not the campaign, and a fixture that has to be regenerated with
the results is a fixture that rots.
"""

from __future__ import annotations

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from fugue.core.executors import executor_slugs  # noqa: E402
from fugue.figs.plotter import (  # noqa: E402
    FIG_WIDTH_IN,
    compact_number,
    executor_label,
    keys_above,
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
    """Columns have to mean the same thing in every panel: the key names them once."""
    df = _grid(2)
    df = df[~((df["exp_id"] == "E01") & (df["series_key"] == "mp"))]
    fig = metric_panels(df, _exps(2), SERIES, COLORS, "metric")
    assert fig is not None
    drawn = [ax for ax in fig.axes if ax.get_title()]
    assert {ax.get_title() for ax in drawn} == {"E01", "E02"}
    for ax in drawn:
        assert ax.get_xlim() == (-0.5, len(SERIES) - 0.5)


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
        assert ax.get_ylim()[0] == 0
        assert ax.get_yscale() == "linear"


def test_the_bars_stand_up_and_the_metric_is_the_vertical_axis() -> None:
    """The rule, which used to be whatever the figure was born as: bars stand
    up, the category is the horizontal axis, the value is read off the
    vertical one. Every bar chart in the package, ablation ladder included.
    See *Bar grammar* in ``figs/plotter.py``.
    """
    fig = metric_panels(_grid(4), _exps(4), SERIES, COLORS, "metric")
    assert fig is not None
    assert fig.get_supylabel() == "metric"
    assert not fig.get_supxlabel()
    for ax in (a for a in fig.axes if a.get_title()):
        # Every bar sits on y = 0 and rises; a horizontal one would have its
        # base on the vertical axis instead.
        bars = [p for p in ax.patches if isinstance(p, Rectangle)]
        assert bars and {round(bar.get_y(), 6) for bar in bars} == {0.0}
        # And the categories are the x positions, unlabelled: the key names
        # them, so a tick under each bar would be the same four words eleven
        # times over.
        assert list(ax.get_xticks()) == []


# ── The key ──────────────────────────────────────────────────────────────────


def _key_labels(handles: list) -> list[str]:
    """The key `keys_above` draws for *handles*, in the order it draws it."""
    fig, ax = plt.subplots()
    keys_above(ax, handles)
    drawn = [text.get_text() for text in fig.legends[0].get_texts()]
    plt.close(fig)
    # A key wide enough to wrap is padded to a rectangle with blank entries.
    return [label for label in drawn if label.strip()]


def _marks(labels: list[str]) -> list:
    return [plt.Line2D([0], [0], marker="o", linestyle="none", label=l) for l in labels]


def test_the_key_reads_in_the_order_the_document_introduces_them() -> None:
    """One order for the whole document, whatever order a figure drew in.

    The scatters built their key from `sorted()` over the slugs and the
    trade-offs from the rows, so the same four names came out as *MPS, Ray,
    Baseline, Modelo Unificado* in one figure and differently in the next.
    """
    expected = [executor_label(slug) for slug in executor_slugs()]
    assert _key_labels(_marks(sorted(expected))) == expected
    assert _key_labels(_marks(list(reversed(expected)))) == expected


def test_a_series_with_a_qualifier_sorts_with_its_executor() -> None:
    """The HPO figures draw one series per scheduler, all of them Ray's."""
    baseline, mps, ray = (executor_label(s) for s in ("seq", "mp", "ray"))
    handles = _marks([f"{ray} (fifo)", mps, f"{ray} (asha)", baseline])
    assert _key_labels(handles) == [baseline, mps, f"{ray} (fifo)", f"{ray} (asha)"]


def test_what_is_not_a_strategy_closes_the_key() -> None:
    """Size classes, reference laws, isocurves: after the strategies, in order."""
    mps = executor_label("mp")
    handles = _marks(["Modelos pequeños", mps, "cada job paga su memoria entera"])
    assert _key_labels(handles) == [
        mps,
        "Modelos pequeños",
        "cada job paga su memoria entera",
    ]


def test_the_number_over_a_bar_is_dropped_once_the_grid_fills_up() -> None:
    """The same threshold `_bar_plot` has always had, and for the same reason.

    Four series over eleven experiments is forty-four numbers in a figure six
    inches wide; rotating them to fit was answering the wrong question. Past the
    threshold the axis carries the magnitude and the table carries the digits.
    """
    sparse = metric_panels(_grid(2), _exps(2), SERIES, COLORS, "metric")
    crowded = metric_panels(_grid(11), _exps(11), SERIES, COLORS, "metric")
    assert sparse is not None and crowded is not None

    def numbers(fig) -> list[str]:
        return [
            t.get_text()
            for ax in fig.axes
            for t in ax.texts
            if t.get_text() not in ("", ax.get_title())
        ]

    assert numbers(sparse), "a grid with room for its numbers should print them"
    assert not numbers(crowded)
