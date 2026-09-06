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
from PIL import Image  # noqa: E402

from fugue.core.executors import executor_slugs  # noqa: E402
from fugue.figs.plotter import (  # noqa: E402
    FIG_HEIGHT_IN,
    FIG_WIDTH_IN,
    LABEL_PT_MAX,
    _bar_plot,
    _metric_figure,
    compact_number,
    executor_label,
    fit_bar_labels,
    keys_above,
    metric_scale,
    nice_top,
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


def _exps(n: int) -> list[str]:
    return [f"E{i:02d}" for i in range(1, n + 1)]


def _drawn(agg: pd.DataFrame, experiments: list[str], series=SERIES):
    """Draw the house bar chart on a bare axes and hand it back to be read."""
    fig, ax = plt.subplots()
    _bar_plot(ax, agg, experiments, series, COLORS, "mean", "std")
    return fig, ax


def _bars(ax) -> list[Rectangle]:
    return [p for p in ax.patches if isinstance(p, Rectangle)]


def test_the_figure_is_the_page_width_and_the_house_height(tmp_path) -> None:
    """The package's one hard layout invariant, and a single height with it:
    two figures side by side in the document have to be two readings of the
    same picture. A chart whose numbers need another row is taller by that
    row — see the wrapping test below."""
    _metric_figure(_grid(3), _exps(3), SERIES, COLORS, "metric", tmp_path, "metric.png")
    with Image.open(tmp_path / "metric.png") as im:
        width_in, height_in = im.width / 300, im.height / 300
    assert width_in == pytest.approx(FIG_WIDTH_IN, abs=0.1)
    assert height_in == pytest.approx(FIG_HEIGHT_IN, abs=0.25)


def test_nothing_to_draw_at_all_writes_no_file(tmp_path) -> None:
    """The callers print a skip line; the document must not get a blank page."""
    _metric_figure(_grid(2), [], SERIES, COLORS, "metric", tmp_path, "empty.png")
    _metric_figure(
        _grid(2).iloc[:0], _exps(2), SERIES, COLORS, "metric", tmp_path, "empty.png"
    )
    assert not list(tmp_path.glob("*.png"))


def test_a_series_missing_from_one_experiment_leaves_its_slot_empty() -> None:
    """Every group has the same bars in the same order, so a gap reads as a gap
    rather than shifting the series next to it under another name."""
    df = _grid(2)
    df = df[~((df["exp_id"] == "E01") & (df["series_key"] == "mp"))]
    fig, ax = _drawn(df, _exps(2))
    bars = _bars(ax)
    assert len(bars) == 2 * len(SERIES)
    assert [round(b.get_height(), 6) for b in bars].count(0.0) == 1
    plt.close(fig)


def test_the_categories_are_the_experiments_on_the_horizontal_axis() -> None:
    fig, ax = _drawn(_grid(4), _exps(4))
    assert [t.get_text() for t in ax.get_xticklabels()] == _exps(4)
    plt.close(fig)


def test_every_bar_starts_at_zero_and_stands_up() -> None:
    """A bar is a length measured from zero, which is why the axis is linear
    and why they are not lying down. See *Bar grammar* in ``figs/plotter.py``."""
    fig, ax = _drawn(_grid(4), _exps(4))
    assert ax.get_yscale() == "linear"
    bars = _bars(ax)
    assert bars and {round(b.get_y(), 6) for b in bars} == {0.0}
    plt.close(fig)


def test_every_bar_carries_its_value_abbreviated() -> None:
    """`1.67k`, not `1667.2`, and upright over every bar."""
    fig, ax = _drawn(_grid(4), _exps(4))
    assert len(ax.texts) == 4 * len(SERIES)
    assert {t.get_rotation() for t in ax.texts} == {0.0}
    plt.close(fig)

    fig, ax = _drawn(_agg([("E01", "seq", 1667.2)]), ["E01"])
    assert {t.get_text() for t in ax.texts} == {"1.67k"}
    plt.close(fig)


def test_the_labels_are_set_as_large_as_they_fit_and_no_larger() -> None:
    """The size is measured off the drawn boxes, not chosen.

    Two labels side by side at very different heights do not collide, which on
    a logarithmic axis is most of them — so the check is whether the boxes
    overlap, not how far apart the bars are. What has to hold is that the
    answer never grows as the chart fills: more bars, no more room.
    """
    sizes = []
    for n_exps in (2, 5, 9):
        fig, ax = _drawn(_grid(n_exps), _exps(n_exps))
        sizes.append(fit_bar_labels(ax))
        plt.close(fig)
    assert sizes[0] == LABEL_PT_MAX
    assert sizes[0] >= sizes[1] >= sizes[2]


def test_a_chart_with_no_room_at_all_loses_its_labels() -> None:
    """Which is what tells `_metric_figure` to wrap the groups over a row."""
    fig, ax = plt.subplots(figsize=(1.2, 3.3))  # a sixth of the page
    _bar_plot(ax, _grid(11), _exps(11), SERIES, COLORS, "mean", "std")
    assert fit_bar_labels(ax) == 0.0
    assert not ax.texts
    plt.close(fig)


def test_the_groups_wrap_until_the_numbers_fit(tmp_path) -> None:
    """Eleven experiments by four strategies is forty-four numbers along 5.8
    inches, and one row cannot hold them; the figure is drawn again with the
    groups wrapped over two rows, and they fit."""
    _metric_figure(_grid(11), _exps(11), SERIES, COLORS, "metric", tmp_path, "wide.png")
    _metric_figure(_grid(2), _exps(2), SERIES, COLORS, "metric", tmp_path, "narrow.png")
    with (
        Image.open(tmp_path / "wide.png") as wide,
        Image.open(tmp_path / "narrow.png") as narrow,
    ):
        # Same size, both of them: a wrapped figure buys width for its numbers
        # and pays in row height, because a taller one stops sharing its page
        # with text.
        for image in (narrow, wide):
            assert image.height / 300 == pytest.approx(FIG_HEIGHT_IN, abs=0.25)
            assert image.width / 300 == pytest.approx(FIG_WIDTH_IN, abs=0.1)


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


def test_the_axis_goes_logarithmic_when_the_campaign_does_not_fit_on_a_linear_one() -> (
    None
):
    """`LOG_SPREAD` is asked of the data, not decided figure by figure.

    Throughput over the eleven base experiments spans 866x: on a linear axis
    nine of them are a hairline under E05 and E06. The HPO figures span under
    15x and stay linear, which is why the two look like the same chart.
    """
    tight = _grid(4)  # 100 to 700: one axis holds it
    fig, ax = plt.subplots()
    _bar_plot(ax, tight, _exps(4), SERIES, COLORS, "mean", "std")
    metric_scale(tight).apply(ax)
    assert ax.get_yscale() == "linear"
    plt.close(fig)

    wide = tight.copy()
    wide.loc[wide["exp_id"] == "E04", "mean"] *= 1000
    fig, ax = plt.subplots()
    _bar_plot(ax, wide, _exps(4), SERIES, COLORS, "mean", "std")
    metric_scale(wide).apply(ax)
    assert ax.get_yscale() == "log"
    # Every bar still inside the frame, which is the point of moving the floor.
    bottom, top = ax.get_ylim()
    assert bottom < wide["mean"].min() and top > wide["mean"].max()
    plt.close(fig)


@pytest.mark.parametrize(
    ("highest", "top", "step"),
    [
        # The case this rule was written for: bars reaching 2.29 under an axis
        # to 7.4, because the scale came from a slice the figure did not draw.
        (2.29, 2.5, 0.5),
        # Choosing the step first and rounding after gives 8 here, since the
        # natural step for a span of six is 2. Trying every step and keeping
        # the one that ends soonest gives 7.
        (5.78, 7.0, 1.0),
        (1.97, 2.5, 0.5),
        (0.85, 1.0, 0.2),
        (10800.0, 12000.0, 2000.0),
        (0.043, 0.05, 0.01),
    ],
)
def test_a_linear_axis_stops_at_a_round_number_above_the_tallest_bar(
    highest, top, step
) -> None:
    assert nice_top(highest) == pytest.approx((top, step))


def test_the_axis_leaves_room_for_the_number_on_the_tallest_bar() -> None:
    """And never so much that the bars sit in the bottom third.

    The rule replaced a flat 25 % of headroom, which on a campaign whose tallest
    bar was an outlier left everything else unreadable.
    """
    for highest in (0.4, 1.0, 2.29, 5.78, 61.8, 455_000.0):
        top, step = nice_top(highest)
        assert top > highest, highest
        assert top / highest <= 1.45, highest
        # The top is a tick, or the frame ends between two of them.
        assert round(top / step) == pytest.approx(top / step)


def _crossed() -> pd.DataFrame:
    """A campaign run both ways: the shape the bar figures now draw from."""
    return pd.DataFrame(
        [
            {
                "exp_id": f"E{i:02d}",
                "executor": s,
                "compile": compiled,
                "T_group": (100.0 * i + 10 * j) * (1.4 if compiled else 1.0),
            }
            for i in range(1, 4)
            for j, s in enumerate(SERIES)
            for compiled in (False, True)
        ]
    )


def test_the_key_reads_the_reference_before_the_treatment() -> None:
    """Both halves of the compile factor sit in one panel, control first.

    Ordered the way `series_order` orders its extras — alphabetically — the two
    levels come out treatment first on a figure whose every ratio is divided by
    the control, and "compilando" happens to sort before "sin compilar". The
    order is the factor's, so it is built rather than sorted.
    """
    from fugue.figs.gen_comparison import _configurations, _series
    from fugue.figs.i18n import pt
    from fugue.figs.plotter import add_series_key

    df = add_series_key(_configurations(_crossed()), ["executor", "configuration"])
    keys, colours, reference = _series(df, SERIES)

    assert len(keys) == 2 * len(SERIES)
    # Read in pairs: each executor's control, then the same executor compiled.
    for control, treated in zip(keys[::2], keys[1::2]):
        assert control.endswith(f"({pt('compile_off')})")
        assert treated.endswith(f"({pt('compile_on')})")
        assert control.split(" (")[0] == treated.split(" (")[0]

    assert reference == keys[0], "the baseline's uncompiled run is the reference"
    # And it is the solid shade of the two, which is the same statement in ink:
    # `shades_of` runs dark to light, so the reference gets the dark end.
    for control, treated in zip(keys[::2], keys[1::2]):
        assert _lightness(colours[control]) < _lightness(colours[treated])


def _lightness(hex_colour: str) -> float:
    import colorsys

    import matplotlib.colors

    return colorsys.rgb_to_hls(*matplotlib.colors.to_rgb(hex_colour))[1]
