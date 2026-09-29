"""An executor's declared sweep, drawn as the tree it declares.

One comparison per sweep, registered from the executor registry rather than
named here (see :mod:`figs.comparisons`): the question this figure answers —
what each extension is worth over the configuration it extends — is a question
about any executor that declares a :class:`~core.executors.features.FeatureSet`
with a :class:`~core.executors.features.Sweep` in it, not about one study
somebody ran once.

Everything positional is gone with it. The rungs used to be six by
construction: ``vals[0]``..``vals[5]`` in the speedup, four literal x
positions, a six-entry list of TikZ connectors, six curated subtitles. A sweep
of five was an ``IndexError`` and one of seven lost its last rungs without
saying so. What replaces them is :class:`Ladder`, which reads the declaration
as the tree it is — a rung extends the fullest earlier rung whose features are
a subset of its own — so the layout, the lines and the table's connectors all
follow from the same reconstruction, and none of them knows what ``streams``
or ``vectorized_fwd`` are.

Output (under the ``out_dir`` the driver passes, for a sweep named ``S``):
  S/
    S_throughput.png
    S_speedup.png
  table_S.tex   (fragment for \\input{})
  table_S.pdf   (standalone compiled by tectonic)

Called by ``fugue plots``; not a command of its own:
    fugue plots --comparison ablation
    fugue plots --comparison ablation --ablation-gpu "NVIDIA L4" --lang en
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import patheffects
from matplotlib.ticker import FuncFormatter, MaxNLocator

from fugue.core.executors import declared_sweeps
from fugue.core.executors.features import Rung, Sweep
from fugue.core.workloads import scheduled_modes, workload_slugs
from fugue.figs.gen_tables import (
    DATASET_NAMES,
    MODEL_NAMES,
    TYPE_NAMES,
    _exec_names_phrase,
    _make_standalone,
    _tex,
    emit_table,
    exp_cells,
    fmt_eff,
    fmt_spd,
    fmt_T,
    fmt_util,
    fmt_vram,
    get_k,
    load_registry,
)
from fugue.figs.i18n import pt, tt
from fugue.figs.plotter import (
    FIG_WIDTH_IN,
    _save,
    compact_number,
    executor_label,
    extract_gpu_name,
    filter_by_gpu,
    fit_bar_labels,
    fit_labels,
    has_feature_signature,
    style_axes,
    tick_number,
)
from fugue.figs.sizes import model_dataset_pairs

# ── The declaration, read as a tree ───────────────────────────────────────────


@dataclass(frozen=True)
class Ladder:
    """The declared sweep, read as the tree it is.

    A rung extends the fullest earlier rung that is a subset of it. That
    reconstructs the fork without this module knowing what ``streams`` is or
    what ``vectorized_fwd`` is: all it looks at is which features each rung
    declares enabled, and whether it compiles.
    """

    sweep: Sweep
    #: Index of each rung's parent; ``None`` for a root.
    parent: tuple[int | None, ...]
    #: The first rung with more than one child, where the ladder divides;
    #: ``None`` for a ladder that never does. Found once here rather than
    #: rescanned on every ``branch()``, which is asked for every bar, every
    #: line and every label.
    fork: int | None

    @property
    def rungs(self) -> tuple[Rung, ...]:
        return self.sweep.rungs

    @classmethod
    def of(cls, sweep: Sweep) -> Ladder:
        rungs = sweep.rungs
        parent: list[int | None] = []
        for i, rung in enumerate(rungs):
            enabled, best = set(rung.enabled), None
            for j in range(i):
                candidate = rungs[j]
                if not set(candidate.enabled) <= enabled:
                    continue
                # One that already compiles the way this rung does first —
                # that is what hangs D+FL off D rather than off B — and among
                # those, the fullest. Ranked the other way round, a compiled
                # rung hangs off an uncompiled one whenever that one happens
                # to declare more features, and is then drawn and connected
                # as a rung of the branch it is not on.
                key = (candidate.compile == rung.compile, len(candidate.enabled))
                if best is None or key > (
                    rungs[best].compile == rung.compile,
                    len(rungs[best].enabled),
                ):
                    best = j
            parent.append(best)
        forks = (k for k in range(len(rungs)) if sum(p == k for p in parent) > 1)
        return cls(sweep, tuple(parent), next(forks, None))

    def children(self, i: int | None) -> list[int]:
        return [k for k, p in enumerate(self.parent) if p == i]

    def is_last(self, i: int) -> bool:
        """Whether this rung is the last child of its own parent."""
        return i == max(self.children(self.parent[i]))

    def path(self, i: int) -> list[int]:
        """From the rung to the root, reversed: the root first."""
        out: list[int] = []
        node: int | None = i
        while node is not None:
            out.append(node)
            node = self.parent[node]
        return out[::-1]

    def depth(self, i: int) -> int:
        return len(self.path(i)) - 1

    def leaves(self) -> list[int]:
        return [i for i in range(len(self.rungs)) if not self.children(i)]

    def branch(self, i: int) -> int:
        """0 = the trunk; 1..n = the branch of the first fork.

        Replaces the ``"streams" in rung.enabled`` test the layout used to
        make — the last place in the drawing that knew which features the
        unified model has.
        """
        if self.fork is None:
            return 0
        path = self.path(i)
        if self.fork not in path or path[-1] == self.fork:
            return 0
        return 1 + self.children(self.fork).index(path[path.index(self.fork) + 1])

    def by_depth(self) -> dict[int, list[int]]:
        """The rungs at each depth, which is where the x axis puts them."""
        grouped: dict[int, list[int]] = {}
        for i in range(len(self.rungs)):
            grouped.setdefault(self.depth(i), []).append(i)
        return dict(sorted(grouped.items()))


# Semantic colours per branch: one hue per branch, and a rung's shade follows
# from where it sits in it. The two branches the thesis also draws in TikZ are
# flat — one tone for the whole branch — so that the two figures separate the
# branches the same way and neither marks the terminal on its own.
#
# Blue and green, and specifically the ones the thesis already uses for its own
# two-way split: ``blue!55`` and ``green!50!black``, the colours its branch
# labels carry. The document's TikZ figures are drawn in that
# washed blue/orange/green grammar, and a pair invented outside it reads as a
# different document. The washes are far enough from the saturated executor
# palette (``core/executors/registry.py``) that neither says "MPS" or "unified
# model" the way the old saturated green and orange did.
#
# The thesis mirrors these values in ``paper/preamble.tex`` (``\definecolor``
# ``branchstreams`` and friends) so the TikZ tree beside this figure encodes the
# same branch with the same colour. Changing one without the other is what put
# the two figures out of step in the first place.
_TRUNK_SHADES: tuple[str, ...] = ("#AAAAAA", "#555555")
# The first two are the pair the document mirrors; a ladder with more
# branches than the thesis draws gets hues that are only this figure's, kept
# clear of the executor palette the same way. Past the fourth they wrap, and
# two branches share a hue — visible, but the positions still separate them.
_BRANCH_SHADES: tuple[tuple[str, ...], ...] = (
    # Las dos que la tesina dibuja van planas: un solo tono por rama. El
    # terminal dejó de marcarse aparte en su TikZ —el tono oscuro decía dos
    # veces lo que el relleno y la posición ya dicen— y una rampa acá volvía a
    # separarlo, que es lo que descalzaba las dos figuras.
    ("#7373FF", "#7373FF"),  # blue!55
    ("#008000", "#008000"),  # green!50!black
    # Las que no tienen contraparte en el documento conservan la rampa: sin un
    # TikZ al lado, el degradé es lo único que ordena los peldaños.
    ("#B07AA1", "#6B4166"),  # mauve
    ("#5FA8A0", "#2E5F59"),  # teal
)


def _shades(branch: int) -> tuple[str, ...]:
    """The hue a branch darkens along. A third branch reuses the first hue."""
    if branch == 0:
        return _TRUNK_SHADES
    return _BRANCH_SHADES[(branch - 1) % len(_BRANCH_SHADES)]


def _ramp(shades: tuple[str, ...], count: int) -> list[str]:
    """``count`` steps between the two ends of a hue, pale to dark.

    Two rungs get the declared pair and nothing is mixed, which is the branch
    length this campaign has and the pair the thesis preamble mirrors. A
    longer branch used to clamp to the last shade, so its third rung onwards
    were painted the same dark end and nothing on the figure told a terminal
    from its parent.

    Not ``plotter.shades_of``, which is the same idea from a single seed
    colour: it clamps lightness to a readable band and so cannot land on the
    two ``\\definecolor`` values this palette has to reproduce.
    """
    if count <= 1:
        return [shades[0]]
    first, last = (
        tuple(int(shade[k : k + 2], 16) for k in (1, 3, 5))
        for shade in (shades[0], shades[-1])
    )
    return [
        "#"
        + "".join(
            f"{round(a + (b - a) * k / (count - 1)):02X}" for a, b in zip(first, last)
        )
        for k in range(count)
    ]


#: Distance between two branches, in bar widths. Wide enough to read as a gap.
_BRANCH_GAP = 1.1

#: Distance between two bars of the same branch.
_BAR_STEP = 0.7


@dataclass(frozen=True)
class Layout:
    """Where each rung's bar goes, its colour, and where the branches divide.

    All three used to be written out by hand — six positions, six colours and
    two separator coordinates, all positional against the sweep. They are what
    the ladder says: bars a step apart inside a branch, a gap between branches,
    the branch's palette darkening by step, and a separator at the midpoint of
    each gap.
    """

    positions: tuple[float, ...]
    #: What each rung's bar is filled with.
    colours: tuple[str, ...]
    #: What the speedup figure draws each rung in: its bar's shade, except on
    #: the trunk, which takes its dark end at every step. The trunk's pale end
    #: is a grey sized to be the first of two bars, and a line drawn in it
    #: disappears into the grid.
    line_colours: tuple[str, ...]
    separators: tuple[float, ...]

    @classmethod
    def of(cls, ladder: Ladder) -> Layout:
        branches = [ladder.branch(i) for i in range(len(ladder.rungs))]
        order: list[int] = []
        for branch in branches:
            if branch not in order:
                order.append(branch)
        counts = {b: branches.count(b) for b in order}

        starts: dict[int, float] = {}
        cursor = 0.0
        for branch in order:
            starts[branch] = cursor
            cursor += _BAR_STEP * counts[branch] + (_BRANCH_GAP - _BAR_STEP)

        ramps = {b: _ramp(_shades(b), counts[b]) for b in order}
        positions: list[float] = []
        colours: list[str] = []
        seen: dict[int, int] = {}
        for branch in branches:
            index = seen.get(branch, 0)
            seen[branch] = index + 1
            positions.append(starts[branch] + _BAR_STEP * index)
            colours.append(ramps[branch][index])

        separators = tuple(
            (starts[later] + starts[earlier] + _BAR_STEP * (counts[earlier] - 1)) / 2
            for earlier, later in zip(order, order[1:])
        )
        lines = tuple(
            _shades(0)[-1] if branch == 0 else colour
            for branch, colour in zip(branches, colours)
        )
        return cls(tuple(positions), tuple(colours), lines, separators)


@dataclass(frozen=True)
class Declaration:
    """A sweep as some executor declares it, with what the figures read off it.

    Resolved through the executor registry by name, so this module never names
    an executor either: ``fugue plots --comparison <sweep>`` finds whoever
    declared ``<sweep>``.
    """

    executor: str
    ladder: Ladder
    layout: Layout
    #: The feature keys this executor declares, which is what tells a token
    #: of a removed feature from one of a feature it still has.
    keys: tuple[str, ...]
    #: ``(compile, features signature)`` per rung, asked of the executor that
    #: runs it rather than transcribed. These strings are what the CSV is
    #: filtered by, so a copy that drifts empties every figure below without
    #: failing anything.
    configs: tuple[tuple[bool, str], ...]

    @classmethod
    def of(cls, sweep: str) -> Declaration:
        for spec, declared in declared_sweeps():
            features = spec.features()
            if declared.name != sweep or features is None:
                continue
            ladder = Ladder.of(declared)
            return cls(
                executor=spec.slug,
                ladder=ladder,
                layout=Layout.of(ladder),
                keys=tuple(f.key for f in features.features),
                configs=tuple(
                    (
                        rung.compile,
                        features.signature(features.values_for(rung.enabled)),
                    )
                    for rung in declared.rungs
                ),
            )
        raise ValueError(f"no registered executor declares a sweep named {sweep!r}")

    @property
    def name(self) -> str:
        return self.ladder.sweep.name

    @property
    def rungs(self) -> tuple[Rung, ...]:
        return self.ladder.rungs

    @property
    def labels(self) -> list[str]:
        """What to call each rung, asked of the executor rather than written
        out again. These were strings kept here, positional against the sweep:
        rename a rung and the figures kept the old word, add one and it was
        drawn under its predecessor's name."""
        return [rung.name for rung in self.rungs]


def tree_prefix(ladder: Ladder, i: int) -> str:
    """The TikZ connector drawing this rung's place in the tree.

    ``\\tcorner`` / ``\\ttee`` / ``\\tvbar`` are defined in the table preamble
    (``gen_tables``). One vertical bar per intermediate ancestor that still has
    siblings below it, a space where it does not, and the corner or the tee at
    the end. It used to be a list of six strings indexed by rung, so a seventh
    rung was an ``IndexError``.
    """
    path = ladder.path(i)[1:]  # without the root, which carries no connector
    if not path:
        return ""
    out, pending = "", 0.0
    for ancestor in path[:-1]:
        if ladder.is_last(ancestor):
            pending += 1.0
        else:
            out += (f"\\hspace{{{pending:.1f}em}}" if pending else "") + r"\tvbar"
            pending = 1.0
    out += f"\\hspace{{{pending:.1f}em}}" if pending else ""
    return out + (r"\tcorner " if ladder.is_last(i) else r"\ttee ")


# ── Which experiments, in which order ─────────────────────────────────────────

#: What an experiment's family says about the workload it runs: how much its
#: jobs have in common, which is the axis this figure is read along. It used to
#: be two lists of the six ids this study was built around — one for the panel
#: rows, one for the table's sub-headings — so a seventh experiment was drawn
#: without a family and printed under "other".
_FAMILY_ORDER = (
    "family_heterogeneous",
    "family_struct_homog",
    "family_pure_homog",
    "family_other",
)


def family_of(cfg: dict) -> str:
    """Which family an experiment belongs to, read off its definition.

    Every question is put to the workload registry rather than to a list of
    slugs, which is what it is there for: several (model, dataset) pairs is
    heterogeneous however the workload stores them, and jobs that are trials
    of one search share the architecture but not the shape of every job. A
    committee or a set of folds shares both. Naming the four built-in types
    here is how a workload from a plugin used to land under "other".
    """
    kind = cfg.get("type", "")
    if kind not in workload_slugs():
        return "family_other"
    if len(model_dataset_pairs(cfg)) > 1:
        return "family_heterogeneous"
    return "family_struct_homog" if kind in scheduled_modes() else "family_pure_homog"


def _order_key(exp_id: str, reg: dict) -> str:
    """El identificador, como en todas las demás tablas del documento.

    Ordenaba por familia y después por clase de tamaño, y mientras la tabla
    rotulaba las tres familias el orden se explicaba solo. Sin esos rótulos
    quedó una secuencia sin motivo visible, y distinta de la de las otras
    cuatro tablas, que van de menor a mayor por identificador.

    No se pierde el apareamiento: las familias son contiguas también en orden
    numérico, de modo que cada fila de la grilla sigue teniendo al lado los dos
    experimentos que se comparan entre sí.
    """
    return exp_id


def _strip_undeclared(features: pd.Series, keys: tuple[str, ...]) -> pd.Series:
    """Drop the tokens of features the declaration no longer has.

    A signature is one token per declared feature, so a token keyed on
    anything else is what a removed flag left behind — ``br:0`` here, from
    the unified model's ``batch_rr``. Written as "keep what is declared"
    rather than as that one token: this figure is drawn for whoever declares
    a ladder now, and an executor whose own feature happened to be keyed
    ``br`` would have had it stripped out of its own rows and matched
    nothing at all.

    Deliberately local rather than a repair in ``plotter.load_data``: this is
    the one report that matches whole signatures against a declaration, and
    every other reader groups on the raw column, where a legacy row and its
    modern twin are two configurations on purpose.
    """

    def declared_only(signature: str) -> str:
        return ",".join(
            token for token in signature.split(",") if token.split(":")[0] in keys
        )

    return features.fillna("").astype(str).map(declared_only)


def _by_the_declaring_executor(decl: Declaration, groups: pd.DataFrame) -> Any:
    """Rows run by the executor whose declaration this figure draws.

    A signature is not enough on its own now that more than one executor
    can declare a sweep: two that share a feature key would write the same
    string, and their runs would be averaged into one cell. An absent column
    excludes nobody, which is what a frame assembled by hand in a test has.
    """
    if "executor" not in groups.columns:
        return pd.Series(True, index=groups.index)
    return groups["executor"] == decl.executor


def sweep_experiments(
    decl: Declaration, groups_df: pd.DataFrame, reg: dict | None = None
) -> list[str]:
    """Experiments that were actually swept, in the order they are drawn.

    The test is "has the first rung", not "has a ``features`` signature": an
    executor with features records a signature on *every* run, so that weaker
    test makes the entire campaign look like a sweep. Nor is "more than one
    configuration" enough — a production pass run with and without
    ``--compile`` writes exactly two of the ladder's signatures.

    What only a sweep produces is its own first rung, every extension off. It
    is also the rung the figure measures every speedup against, so an
    experiment without it has nothing to plot anyway.
    """
    needed = {"features", "compile", "exp_id"}
    if groups_df.empty or needed - set(groups_df.columns) or not decl.configs:
        return []
    compiled_baseline, baseline_features = decl.configs[0]
    # Read off the columns rather than out of a copy of the frame: this is
    # asked of the unfiltered results three times per render.
    swept = groups_df[
        (_strip_undeclared(groups_df["features"], decl.keys) == baseline_features)
        & (groups_df["compile"].astype(bool) == compiled_baseline)
        & _by_the_declaring_executor(decl, groups_df)
    ]
    present = set(swept["exp_id"].dropna().unique())
    registry = reg if reg is not None else load_registry()
    return sorted(present, key=lambda exp: _order_key(exp, registry))


def _families(exps: list[str], reg: dict) -> list[tuple[str, list[str]]]:
    """The experiments to be drawn, grouped by family, families in their order.

    Every member of a family, not a run of neighbours: ``generate`` sorts the
    experiments before it draws them, but ``gen_sweep_table`` takes a list
    from its caller too, and grouping by adjacency printed one sub-heading
    twice for a list that happened to interleave.
    """
    of = {exp: family_of(reg.get(exp, {})) for exp in exps}
    grouped = [(f, [e for e in exps if of[e] == f]) for f in _FAMILY_ORDER]
    return [(family, members) for family, members in grouped if members]


# ── Data loading ──────────────────────────────────────────────────────────────


def load_sweep(
    decl: Declaration,
    groups_df: pd.DataFrame,
    gpu_filter: str | None = None,
    experiments: list[str] | None = None,
) -> pd.DataFrame:
    """Return the rows of the sweep: swept experiments, with a signature.

    ``experiments`` defaults to whatever the results show was actually swept
    (see :func:`sweep_experiments`) — filtering only on "has a signature" would
    pull in every production run of that executor, since those record one too.

    Legacy rows (pre-batch_rr removal) include a ``,br:0`` or ``,br:1`` token
    that is stripped here so the declared signatures match both old and new
    rows uniformly.
    """
    if experiments is None:
        experiments = sweep_experiments(decl, groups_df)
    mask = (
        has_feature_signature(groups_df)
        & groups_df["exp_id"].isin(experiments)
        & _by_the_declaring_executor(decl, groups_df)
    )
    df = groups_df[mask].copy()

    if "features" in df.columns:
        df["features"] = _strip_undeclared(df["features"], decl.keys)

    df = filter_by_gpu(df, gpu_filter)

    return df.reset_index(drop=True)


# ── Lookup helpers ────────────────────────────────────────────────────────────

#: One cell of the sweep: what (experiment, rung) measured, by column.
Cells = dict[tuple[str, bool, str], dict[str, float]]


def _get_metric(
    agg: Cells,
    decl: Declaration,
    exp_id: str,
    config_idx: int,
    col: str,
) -> float:
    """Return `col` for (exp_id, config_idx); NaN if that cell never ran.

    Indexed by the key ``_build_agg`` groups on, so a cell is a lookup rather
    than three boolean masks over the whole frame: this is asked once per
    (experiment, rung, column) and the table alone asks it two hundred times.
    """
    compile_, features = decl.configs[config_idx]
    row = agg.get((exp_id, compile_, features))
    value = float("nan") if row is None else row.get(col, float("nan"))
    return float(value)


def _get_throughput(agg: Cells, decl: Declaration, exp_id: str, i: int) -> float:
    return _get_metric(agg, decl, exp_id, i, "throughput_group")


def _build_agg(df: pd.DataFrame) -> Cells:
    """One cell per (exp_id, compile, features), averaging repeated runs.

    Returned as a mapping rather than a frame: every reader of it wants one
    cell at a time, and ``compile`` is normalised to ``bool`` here so a column
    that came back from CSV as an object does not miss its own key.
    """
    cols = ["throughput_group", "T_group", "gpu_util_mean"]
    if "vram_peak_mb" in df.columns:
        cols.append("vram_peak_mb")
    # Energy efficiency is a ratio of two aggregated columns, so both have to
    # survive the groupby. Averaging the ratio per run instead would weight a
    # short run the same as a long one within the same cell.
    cols += [c for c in ("total_samples", "energy_group") if c in df.columns]
    grouped = df.groupby(["exp_id", "compile", "features"])[cols].mean()
    return {
        (str(exp), bool(compiled), str(features)): dict(row)
        for (exp, compiled, features), row in grouped.iterrows()
    }


def _get_eff(agg: Cells, decl: Declaration, exp_id: str, i: int) -> float:
    """Samples per joule for one cell; NaN where either term is missing."""
    samples = _get_metric(agg, decl, exp_id, i, "total_samples")
    energy = _get_metric(agg, decl, exp_id, i, "energy_group")
    if math.isnan(samples) or math.isnan(energy) or energy <= 0:
        return float("nan")
    return samples / energy


# ── Strings ───────────────────────────────────────────────────────────────────


def _speedup_ylabel(decl: Declaration) -> str:
    """What the speedup is measured against: the first rung, of that executor.

    Built rather than written out, which is what makes the string neutral:
    the keys used to be spelled ``ablation_*`` whether they described the
    figure, the campaign it was run on, or the executor that declared it, and
    the speedup's said "Baseline del Modelo Unificado" outright.
    """
    return pt("sweep_speedup_ylabel").format(
        rung=decl.labels[0],
        executor=executor_label(decl.executor),
    )


# ── Plots ─────────────────────────────────────────────────────────────────────

#: Outer white left around both grids when they are saved. The tight
#: bounding box crops to the ink, which put the top row's titles and the
#: bottom row's labels flush against the edge of the file. It is the only
#: way to add that margin — a margin left inside the figure is exactly what
#: a tight box removes — and it is small because it widens the file too: a
#: file wider than the text block is one LaTeX scales down, type included.
_OUTER_PAD_IN = 0.045

#: Left margin the family labels are written into, as a fraction of the
#: figure. Constrained layout only reserves room for what it owns, and a
#: ``fig.text`` is not that: the labels were written at x = 0.01 over a grid
#: that had already been laid out flush to the left edge, so each family name
#: landed on top of the ``Baseline`` / ``Vmap`` tick labels of its first row.
_FAMILY_MARGIN = 0.095


def gen_sweep_plots(
    decl: Declaration,
    agg: Cells,
    out_dir: Path,
    exps: list[str],
    reg: dict,
    gpu_name: str | None = None,
) -> None:
    """Generate <sweep>_throughput.png and <sweep>_speedup.png into out_dir."""
    if not exps:
        print("  No swept rows — skipping plots.")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_throughput(decl, agg, out_dir, exps, reg, gpu_name=gpu_name)
    _plot_speedup(decl, agg, out_dir, exps, gpu_name=gpu_name)


def _row_centres(fig, axes_flat: list) -> tuple[float, ...]:
    """The vertical centre of each row of panels, in figure coordinates.

    Measured rather than written down: the three positions used to be a literal
    ``(0.83, 0.51, 0.18)``, which is only true of one layout — add a strip at
    the top of the figure and every label slides off the row it names.
    """
    fig.canvas.draw()  # constrained layout settles before anything is measured
    rows = [axes_flat[i] for i in range(0, len(axes_flat), 2)]
    boxes = [ax.get_position() for ax in rows]
    return tuple((box.y0 + box.y1) / 2 for box in boxes)


# Hand-written subtitles for the six experiments this sweep was built around:
# they say what makes each one interesting ("HPO bs variable"), which no field
# in the registry records. Anything else swept gets a description derived from
# its definition — indexing this dict directly meant a KeyError the moment
# somebody swept an experiment of their own.
SWEPT_EXP_DESC: dict[str, str] = {
    "E16": r"Multi-model hetero.\,(K=3)",
    "E17": r"NLP+CV\,(K=3)",
    "E15": r"HPO bs\,variable\,(K=9)",
    "E12": r"HPO bs\,variable\,(K=6)",
    "E06": r"Ensemble\,(K=15)",
    "E01": r"Ensemble\,(K=3)",
}


def exp_description(exp_id: str, reg: dict | None = None) -> str:
    """Subtitle for one experiment: the curated one, or its type and K."""
    known = SWEPT_EXP_DESC.get(exp_id)
    if known:
        return known
    cfg = (reg if reg is not None else load_registry()).get(exp_id, {})
    kind = TYPE_NAMES.get(cfg.get("type", ""), cfg.get("type", "?"))
    return rf"{kind}\,(K={get_k(cfg)})"


def _draw_family_labels(fig, y_positions: tuple[float, ...], keys: list[str]) -> None:
    """Name each row's family down the left edge of the grid."""
    # The grid is pushed right first, so the strip the labels are about to be
    # written into is empty.
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(rect=(_FAMILY_MARGIN, 0, 1 - _FAMILY_MARGIN, 1))
    for y, key in zip(y_positions, keys):
        fig.text(
            0.008,
            y,
            pt(key),
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            rotation=90,
            color="#444444",
        )


def _row_families(exps: list[str], reg: dict) -> list[str] | None:
    """One family key per row of the 2-column grid, or None when they do not
    line up with the rows.

    The labels name the rows, so they only apply when each row holds one
    family and no family runs over two rows. On the canonical campaign — three
    families of two — that is the 3x2 grid they were written for; on any other
    set of experiments they would be captions for groups that are not there.
    """
    families = [family_of(reg.get(exp, {})) for exp in exps]
    rows = [families[i : i + 2] for i in range(0, len(families), 2)]
    keys = [row[0] for row in rows]
    if any(len(set(row)) != 1 for row in rows) or len(set(keys)) != len(keys):
        return None
    return keys


def _grid(exps: list[str], height_per_row: float) -> tuple:
    """A 2-column grid with as many rows as the experiments need."""
    rows = math.ceil(len(exps) / 2)
    fig, axes = plt.subplots(
        rows,
        2,
        figsize=(FIG_WIDTH_IN, height_per_row * rows * 0.52),
        squeeze=False,
        layout="constrained",
    )
    axes_flat = [axes[r][c] for r in range(rows) for c in range(2)]
    for spare in axes_flat[len(exps) :]:
        spare.axis("off")
    return fig, axes_flat


def _plot_throughput(
    decl: Declaration,
    agg: Cells,
    out_dir: Path,
    exps: list[str],
    reg: dict,
    gpu_name: str | None = None,
) -> None:
    labels = decl.labels
    n_configs = len(labels)
    positions = decl.layout.positions

    fig, axes_flat = _grid(exps, height_per_row=3.85)
    families = _row_families(exps, reg)

    for ax, exp_id in zip(axes_flat, exps):
        vals = [_get_throughput(agg, decl, exp_id, i) for i in range(n_configs)]
        drawn = [v for v in vals if not math.isnan(v) and v > 0]
        top = max(drawn) if drawn else 0.0

        for i, (val, color) in enumerate(zip(vals, decl.layout.colours)):
            bar_val = val if not math.isnan(val) else 0.0
            # The last rung declared is the configuration the executor ships
            # with every extension on, which is what the rest of the campaign
            # ran: hatched, so it can be picked out of its own branch.
            hatch = "//" if i == n_configs - 1 else None
            ax.bar(
                positions[i],
                bar_val,
                color=color,
                hatch=hatch,
                edgecolor="white" if hatch is None else "#555555",
                width=0.6,
            )

            if not math.isnan(val) and val > 0:
                # Same as every other bar chart in the package: the value,
                # abbreviated, over its own bar. Six bars in a half-width panel
                # leave room for it upright.
                ax.annotate(
                    compact_number(val),
                    (positions[i], val),
                    textcoords="offset points",
                    xytext=(0, 3),
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#3a3a3a",
                )

        # Where one branch of the ladder ends and the next begins.
        for x in decl.layout.separators:
            ax.axvline(x=x, color="#cccccc", linestyle="--", linewidth=0.8)

        # The rung's name under its own bar. Standing bars put the category on
        # the horizontal axis, which is where every other bar chart in the
        # package has it; the value is read off the vertical axis, and the
        # digits live in the table.
        ax.set_xticks(positions)
        # Tilted: "Baseline" and "Vmap" are wider than the 0.7 units between
        # their bars, and upright they printed as one word.
        ax.set_xticklabels(labels, fontsize=6.5, rotation=30, ha="right")
        # The extremes, not the first and last rung: a branch is laid out
        # where the branch order puts it, and a sweep that declares its
        # branches interleaved has its widest bar somewhere in the middle of
        # the list. Framing on the ends dropped whole branches off the panel.
        ax.set_xlim(min(positions) - 0.55, max(positions) + 0.55)
        if top > 0:
            # Room for the label over the tallest bar.
            ax.set_ylim(0, top * 1.18)
        # Thousands on the ticks: spelled out they are six digits each, which
        # matplotlib answers past a million by moving the magnitude into a
        # loose `1e6` printed beside the panel.
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: tick_number(v)))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
        ax.tick_params(labelsize=7)
        desc = exp_description(exp_id).replace(r"\,", " ")
        ax.set_title(f"{exp_id}: {desc}", fontsize=8)
        style_axes(ax, grid="y")

    # The same measurement as every other bar chart: the numbers are set as
    # large as they fit, and at one size across the panels.
    sizes = [fit_bar_labels(ax) for ax in axes_flat[: len(exps)]]
    if all(sizes):
        for ax in axes_flat[: len(exps)]:
            for text in ax.texts:
                text.set_fontsize(min(sizes))

    if families:
        _draw_family_labels(fig, _row_centres(fig, axes_flat), families)
    # Placed by hand between the family names and the panels: left to itself it
    # lands on the far edge, on top of the family label of the middle row.
    fig.supylabel(
        pt("sweep_throughput_ylabel"),
        x=0.055 if families else 0.01,
        fontsize=8.5,
    )

    _save(
        fig,
        out_dir,
        f"{decl.name}_throughput.png",
        gpu_name=gpu_name,
        pad_inches=_OUTER_PAD_IN,
    )


#: A value printed beside its marker lands on the ladder it annotates --
#: the two branches run within a few percent of each other on most
#: experiments, so there is no offset that clears both lines. A white halo
#: lets the number cross one and stay legible.
_LABEL_HALO = [patheffects.withStroke(linewidth=2.6, foreground="white")]

#: The two rows the fork's labels sit on, and where a lone trunk label goes:
#: between them, so no row reads as more important than the other — derived,
#: because moving one row and leaving the single label behind is not a
#: decision anybody would make on purpose.
_ROW_UPPER = -6
_ROW_LOWER = -16
_ROW_SINGLE = (_ROW_UPPER + _ROW_LOWER) // 2


def _chains(ladder: Ladder) -> list[tuple[int, ...]]:
    """The tree as polylines: one per run of edges that share a branch.

    Not one per root-to-leaf path — the trunk is on every path, and drawing it
    once per leaf paints it in the last leaf's colour. Not one per edge
    either: a polyline mitres its own corners and a chain of separate segments
    does not, so the fork would read as two lines meeting rather than one
    turning.
    """
    chains: dict[tuple[int, ...], None] = {}  # a set that keeps its order
    for leaf in ladder.leaves():
        path = ladder.path(leaf)
        if len(path) < 2:
            # A root with no children: one point, no edge to hang it off.
            chains[(leaf,)] = None
            continue
        run, branch = [path[0]], ladder.branch(path[1])
        for parent, child in zip(path, path[1:]):
            if ladder.branch(child) != branch:
                chains[tuple(run)] = None
                run, branch = [parent], ladder.branch(child)
            run.append(child)
        chains[tuple(run)] = None
    return list(chains)


def _label_rows(count: int) -> list[int]:
    """Where the rung names at one x position are written.

    One rung to a depth writes between the two rows, on the axis it belongs
    to. Past the fork a depth carries one rung per branch, so they stack, and
    the colour says which is which.
    """
    if count == 1:
        return [_ROW_SINGLE]
    step = _ROW_LOWER - _ROW_UPPER
    return [_ROW_UPPER + step * k for k in range(count)]


#: Where a value sits relative to its own marker. Above on a lone rung;
#: alternating above and below where a depth carries several, one slot each,
#: because the branches run within a few percent of each other on most
#: experiments and two numbers on one side of one x land on top of each
#: other. The offsets used to be chosen by branch number, which gave every
#: odd branch the same slot.
_VALUE_ALONE = 8
_VALUE_ABOVE = 7
_VALUE_BELOW = -8
_VALUE_STEP = 9


def _value_rows(count: int) -> list[int]:
    """The vertical offset of each value printed at one x position."""
    if count == 1:
        return [_VALUE_ALONE]
    rows = []
    for k in range(count):
        away = _VALUE_STEP * (k // 2)
        rows.append(_VALUE_ABOVE + away if k % 2 == 0 else _VALUE_BELOW - away)
    return rows


def _plot_speedup(
    decl: Declaration,
    agg: Cells,
    out_dir: Path,
    exps: list[str],
    gpu_name: str | None = None,
) -> None:
    """One subplot per experiment showing the declared ladder as a tree.

    Every root-to-leaf path is a line, each edge drawn once in the colour of
    the branch it belongs to — the trunk is shared by every path, and painting
    it once per leaf drew it in the last leaf's colour. A terminal carries its
    branch's colour and nothing more: the TikZ tree facing this figure in the
    thesis stopped marking it apart, and a darker end here put the two out of
    step.

    The x of a rung is its depth, so the fork's two rungs land on one tick and
    the ladder is as wide as it is deep.
    """
    ladder, colours = decl.ladder, decl.layout.line_colours
    fig, axes_flat = _grid(exps, height_per_row=13 / 3)
    # The tree is the same on every panel; only the numbers change.
    by_depth = ladder.by_depth()
    depths = [ladder.depth(i) for i in range(len(decl.rungs))]
    chains = _chains(ladder)

    for ax, exp_id in zip(axes_flat, exps):
        vals = [_get_throughput(agg, decl, exp_id, i) for i in range(len(decl.rungs))]
        base = vals[0]

        def _spd(v: float, base: float = base) -> float:
            if math.isnan(v) or math.isnan(base) or base <= 0:
                return float("nan")
            return v / base

        spd = [_spd(v) for v in vals]

        ax.axhline(y=1.0, color="#dcdcdc", linestyle="--", linewidth=0.9)

        # One line per run of same-branch edges, so the trunk is drawn once
        # however many leaves hang off it, and in its own colour.
        for chain in chains:
            # The chain's colour is the branch's, which is the colour of
            # the rung it is entered at — its second node, since a run
            # starts at the parent it hangs off.
            ax.plot(
                [depths[i] for i in chain],
                [spd[i] for i in chain],
                color=colours[chain[1] if len(chain) > 1 else chain[0]],
                marker="o",
                markersize=4.5,
                linewidth=1.4,
            )

        # Where a value sits relative to its own line. Beside it — which is
        # what a horizontal offset gives — is on top of it, and the branches
        # run within a few percent of each other on most experiments, so there
        # is no horizontal offset that clears both. Off the line instead: the
        # branches alternate above and below, the trunk writes above, and the
        # halo carries whichever still has to cross something.
        for depth, rungs in by_depth.items():
            for i, offset in zip(rungs, _value_rows(len(rungs))):
                if math.isnan(spd[i]):
                    continue
                ax.annotate(
                    f"{spd[i]:.2f}×",
                    (depth, spd[i]),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center",
                    va="baseline" if offset > 0 else "top",
                    fontsize=6.5,
                    color=colours[i],
                    path_effects=_LABEL_HALO,
                )

        # Every tick label out of the same mechanism, at the same size, on the
        # same rows. Two of them used to be real xticklabels and the rest
        # hand-placed annotations, which is why the trunk read smaller and sat
        # higher than the branches: nothing was choosing that, matplotlib was.
        ax.set_xticks(list(by_depth))
        ax.set_xticklabels([])
        for depth, rungs in by_depth.items():
            for rung, offset in zip(rungs, _label_rows(len(rungs))):
                ax.annotate(
                    decl.labels[rung],
                    xy=(depth, 0),
                    xycoords=("data", "axes fraction"),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=7,
                    color=colours[rung],
                )

        ax.set_xlim(-0.3, max(depths) + 0.3)
        y_vals = [v for v in spd if not math.isnan(v)]
        if y_vals:
            y_min, y_max = min(y_vals), max(y_vals)
            # Room for the numbers, above and below. Every point on this
            # figure carries its value, printed above it on the trunk and
            # beside it on the branches, and the old margins were sized for
            # the markers alone: the topmost label ran into the panel title
            # and the bottom one sat on the axis. A ladder whose two ends are
            # equal — every rung within noise of the baseline — still gets the
            # constant term, or the margin collapses with the range.
            margin = (y_max - y_min) * 0.34 + 0.045
            ax.set_ylim(y_min - margin, y_max + margin)

        # The terminal rung's value is written 8 pt to the right of a marker
        # sitting on the last tick, so it lands outside a frame that stops
        # there — 13.6 pt outside, on every panel, hanging in the gutter
        # between the columns. Widening x for the numbers is the same fix the
        # power plane got, and only x: the y margins above were sized on
        # purpose and a label hanging off an end must not stretch them.
        fit_labels(ax, [t for t in ax.texts if "×" in t.get_text()], axis="x")

        desc = exp_description(exp_id).replace(r"\,", " ")
        ax.set_title(f"{exp_id}: {desc}", fontsize=8)
        style_axes(ax, grid="y")

    # One label for the whole grid: repeated per panel, at page width each
    # copy runs into the neighbouring column, and they all say the same.
    fig.supylabel(_speedup_ylabel(decl), fontsize=8.5)

    _save(
        fig,
        out_dir,
        f"{decl.name}_speedup.png",
        gpu_name=gpu_name,
        pad_inches=_OUTER_PAD_IN,
    )


# ── Table ─────────────────────────────────────────────────────────────────────


#: Footnote markers, in the order they are handed out.
_MARKERS = (r"\dag", r"\ddag", r"\S", r"\P")


def _marker(index: int) -> str:
    """The ``index``-th footnote mark, doubled once the four run out.

    Wrapping instead would hand a fifth experiment the mark the first one
    already has, which is two rows pointing at each other's footnote —
    exactly the wrong-PDF-without-an-exception this function was rewritten to
    stop. A repeated mark takes braces to stay one superscript; a single one
    does not, and is left as it was written.
    """
    token = _MARKERS[index % len(_MARKERS)] * (index // len(_MARKERS) + 1)
    return f"$^{token}$" if index < len(_MARKERS) else f"$^{{{token}}}$"


def footnotes(reg: dict, exps: list[str]) -> dict[str, tuple[str, str]]:
    """Marker and text per experiment in the table that trains several pairs.

    Derived, and only for the experiments actually drawn. The two of this
    campaign were written out by hand and emitted unconditionally, so a table
    of somebody else's experiments printed "LeNet/MNIST $+$ ..." under rows
    that contain none of it — the one place here that produced a wrong PDF
    rather than an exception.
    """
    out: dict[str, tuple[str, str]] = {}
    for exp in exps:
        pairs = model_dataset_pairs(reg.get(exp, {}))
        if len(pairs) < 2:
            continue
        marker = _marker(len(out))
        detail = " $+$ ".join(
            f"{MODEL_NAMES.get(str(model or ''), _tex(str(model or '')))}/"
            f"{DATASET_NAMES.get(str(data or ''), _tex(str(data or '')))}"
            for model, data in pairs
        )
        out[exp] = (marker, f"{marker} {detail}.")
    return out


def _exp_cells(reg: dict, exp_id: str, marker: str) -> tuple[str, str, str, str]:
    """The (model, dataset, N, type) identity columns for one experiment.

    The display names and the rule for reading them live in ``gen_tables``,
    once: this used to be a copy that returned a Spanish literal whatever
    ``--lang`` said, and read ``cfg["models"]`` by hand instead of asking the
    workload how it stores its pairs.
    """
    cfg = reg.get(exp_id, {})
    # An id the registry does not carry names nothing, and a blank cell in a
    # table of six columns reads as a rendering fault rather than a gap.
    model, dataset, kind = (cell or "---" for cell in exp_cells(cfg))
    if len(model_dataset_pairs(cfg)) != 1:
        # The model column already names the shape and the footnote names the
        # models; the type column would say the same word a third time.
        kind = "---"
    return f"{model}{marker}", dataset, str(get_k(cfg) or "---"), kind


def _spd_legend(decl: Declaration) -> str:
    """The legend names the rung the speedup is measured against.

    Substituted by hand rather than with ``format``: the string is LaTeX
    and every other brace in it is the document's, not a placeholder.
    """
    return tt("legend_spd_base").replace("{rung}", _tex(decl.labels[0]))


def _caption(decl: Declaration, groups: list[tuple[str, list[str]]]) -> str:
    """What the standalone preview says the table is.

    Built from the groups that appeared rather than naming six experiments in
    three families that a second campaign would not have.
    """
    named = [f"{tt(key).lower()} ({', '.join(exps)})" for key, exps in groups]
    joined = _exec_names_phrase(named) if named else ""
    return tt("caption_sweep").format(
        # Escaped: the label falls back to the one the executor registered and
        # then to its slug, and a slug in this project carries an underscore.
        executor=_tex(executor_label(decl.executor)),
        n=sum(len(exps) for _, exps in groups),
        groups=joined,
    )


def gen_sweep_table(
    decl: Declaration,
    agg: Cells,
    exps: list[str],
    reg: dict,
) -> tuple[str, list[tuple[str, list[str]]]]:
    """The LaTeX fragment (rows = experiments + config sub-rows), and the
    families it grouped them into, which is what the caption names.

    Columns: Exp. | Model | Dataset | N | Type | Configuration | T(s) | U(%) |
    Eff.(samples/J) | VRAM | Spd.

    The shading marks the row that won on speedup, and it covers the whole
    line: the other columns are that row's, not separate winners. It is the
    rule the base and HPO tables already follow, where the fastest executor's
    time, utilization, efficiency and speedup are shaded together.
    Best per experiment = config with lowest T_group.
    """
    labels = decl.labels

    def get_t(exp: str, cfg: int) -> float:
        return _get_metric(agg, decl, exp, cfg, "T_group")

    def get_u(exp: str, cfg: int) -> float:
        return _get_metric(agg, decl, exp, cfg, "gpu_util_mean")

    best_cfg: dict[str, int] = {}
    for exp in exps:
        vals = {i: get_t(exp, i) for i in range(len(decl.configs))}
        valid = {i: v for i, v in vals.items() if not math.isnan(v)}
        if valid:
            best_cfg[exp] = min(valid, key=lambda i: valid[i])

    marks = footnotes(reg, exps)

    # Exp + Model + Dataset + N + Type + Config + T + U + Ef + VRAM + Spd.
    # Ef. sits beside the time it is traded against: this is the only table in
    # the document where the energy cost of each extension can be read off.
    body: list[str] = [
        r"\begingroup",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.2}",
        # 6.2 pt of gutter brings the eleven columns to the 16 cm measure.
        r"\setlength{\tabcolsep}{6.2pt}",
        # Centred like every other generated table: a fragment that centres
        # itself lands the same way wherever it is input.
        r"\begin{adjustbox}{center}",
        r"\begin{tabular}{@{} l l l c l l r r r c r @{}}",
        r"\toprule",
        (
            f"\\textbf{{{tt('col_exp')}}} & \\textbf{{{tt('col_model')}}} &"
            f" \\textbf{{{tt('col_dataset')}}} & \\textbf{{{tt('col_n')}}} &"
            f" \\textbf{{{tt('col_type')}}} & \\textbf{{{tt('col_config')}}} &"
            f" \\textbf{{{tt('col_time')}}}\\,(s) & \\textbf{{$U$\\,(\\%)}}"
            f" & \\textbf{{{tt('col_eff')}}}\\,{tt('unit_eff')}"
            f" & \\textbf{{VRAM}} & \\textbf{{Spd}} \\\\"
        ),
        r"\midrule",
    ]

    # Las filas van en orden de familia ---heterogéneos primero, después los
    # que comparten arquitectura pero no forma, después los que comparten las
    # dos--- pero sin rotularlo: el documento que imprime esta tabla no define
    # esas tres clases en ningún lado, y un encabezado que nombra una taxonomía
    # que el lector no tiene deja tres grupos sin explicar. El texto que
    # acompaña a la tabla ya recorre los experimentos y dice qué aporta cada
    # uno.
    # Las familias se siguen calculando porque el pie de la vista previa las
    # nombra, pero ya no ordenan ni parten las filas.
    groups = _families(exps, reg)

    for e_idx, exp in enumerate(exps):
        marker = marks.get(exp, ("", ""))[0]
        model_cell, dataset_cell, n_str, kind_cell = _exp_cells(reg, exp, marker)
        t_base = get_t(exp, 0)
        for cfg_idx, cfg_label in enumerate(labels):
            t_val = get_t(exp, cfg_idx)
            u_val = get_u(exp, cfg_idx)
            spd = (
                t_base / t_val
                if not math.isnan(t_val) and not math.isnan(t_base) and t_val > 0
                else float("nan")
            )
            is_best = best_cfg.get(exp) == cfg_idx
            t_str = fmt_T(t_val)
            u_str = fmt_util(u_val)
            vram_val = _get_metric(agg, decl, exp, cfg_idx, "vram_peak_mb")
            vram_str = fmt_vram(vram_val)
            eff_str = fmt_eff(_get_eff(agg, decl, exp, cfg_idx))
            spd_str = fmt_spd(spd)
            if is_best:
                t_str, u_str, eff_str, vram_str, spd_str = (
                    r"\cellcolor{best}\textbf{" + c + "}"
                    for c in (t_str, u_str, eff_str, vram_str, spd_str)
                )
            cfg_cell = tree_prefix(decl.ladder, cfg_idx) + _tex(cfg_label)
            # Exp/Model/Dataset/N/Type only on the first sub-row
            if cfg_idx == 0:
                row = (
                    f"{exp} & {model_cell} & {dataset_cell} & {n_str} & {kind_cell}"
                    f" & {cfg_cell} & {t_str} & {u_str} & {eff_str}"
                    f" & {vram_str} & {spd_str} \\\\"
                )
            else:
                row = (
                    f" & & & & & {cfg_cell}"
                    f" & {t_str} & {u_str} & {eff_str}"
                    f" & {vram_str} & {spd_str} \\\\"
                )
            body.append(row)

        # Un experimento se separa del siguiente con aire y nada más: la regla
        # que dividía las familias era el otro miembro del encabezado que
        # salió, y sin nombre deja tres bloques sin explicar en lugar de tres
        # encabezados sin explicar.
        if e_idx < len(exps) - 1:
            body.append(r"\addlinespace[2pt]")

    footnote_lines = "\n".join(detail for _, detail in marks.values())
    body += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"",
        r"\vspace{6pt}",
        r"\noindent{\scriptsize"
        + "\n"
        + tt("legend_t")
        + "\n"
        + tt("legend_u")
        + "\n"
        + tt("legend_eff")
        + "\n"
        + tt("legend_vram")
        + "\n"
        + _spd_legend(decl)
        + "\n"
        + footnote_lines
        + "\n"
        + r"}",
        r"\endgroup",
    ]
    return "\n".join(body), groups


# ── Public API ────────────────────────────────────────────────────────────────


def generate(
    sweep: str,
    groups_raw: pd.DataFrame,
    individual_raw: pd.DataFrame,
    out_dir: Path,
    *,
    gpu_filter: str | None = None,
    experiments: list[str] | None = None,
) -> None:
    """Generate the plots and the table of one declared sweep.

    Parameters
    ----------
    sweep:
        The sweep's name, which is also this comparison's slug: the executor
        that declares it is looked up rather than named.
    groups_raw:
        Full master_groups DataFrame (unfiltered).
    individual_raw:
        Full master_individual DataFrame (unfiltered, unused but kept for
        signature uniformity with the other generators).
    out_dir:
        Root output directory. Plots go into out_dir/<sweep>/; table files
        go directly into out_dir/.
    gpu_filter:
        If given, filter the rows to gpu_name == gpu_filter.
    """
    decl = Declaration.of(sweep)
    df = load_sweep(decl, groups_raw, gpu_filter=gpu_filter, experiments=experiments)
    if df.empty:
        gpu_info = f" for {gpu_filter}" if gpu_filter else ""
        print(f"  [{sweep}] No swept data found{gpu_info} — skipping.")
        return

    reg = load_registry()
    exps = sweep_experiments(decl, df, reg)
    if not exps:
        # Rows of the sweep, but not its first rung: the GPU filter kept the
        # card the extensions ran on and dropped the one the baseline did.
        # There is nothing to measure against, and a table of no experiments
        # still compiles — into a header and a caption naming none.
        print(f"  [{sweep}] No first rung under this filter — skipping.")
        return
    gpu_label = extract_gpu_name(df)
    plot_dir = out_dir / sweep
    gpu_info = f" ({gpu_label})" if gpu_label else ""
    print(f"{'=' * 60}")
    print(f"  [{sweep}] plots + table_{sweep}{gpu_info}")
    print(f"  Experiments : {exps}")
    agg = _build_agg(df)
    gen_sweep_plots(decl, agg, plot_dir, exps, reg, gpu_name=gpu_label)
    # Built once: the standalone preview is the same fragment with a caption
    # around it, and rendering the body twice to get one of each was the
    # whole table's worth of lookups repeated.
    fragment, groups = gen_sweep_table(decl, agg, exps, reg)
    emit_table(
        out_dir,
        f"table_{sweep}",
        fragment,
        _make_standalone(
            fragment,
            _caption(decl, groups),
            f"tab:{decl.name}",
            "250mm",
            "160mm",
        ),
    )
    print()


# ── This figure's place in `fugue plots` ─────────────────────────────────────


def rows(groups_raw: pd.DataFrame, sweep: str) -> pd.Series:
    """The rows this sweep draws from, for resolving ``--<sweep>-gpu auto``.

    The swept *rows*, not every row of those experiments: the same experiments
    also ran under the other executors, often on another card, and counting
    those picks the wrong GPU and then filters the whole figure away.
    """
    decl = Declaration.of(sweep)
    swept = sweep_experiments(decl, groups_raw)
    return (
        groups_raw["exp_id"].isin(swept)
        & has_feature_signature(groups_raw)
        & _by_the_declaring_executor(decl, groups_raw)
    )


def generate_comparison(ctx, sweep: str) -> None:
    """Entry point for the comparison registry."""
    generate(
        sweep,
        ctx.groups,
        ctx.individual,
        ctx.out_dir,
        gpu_filter=ctx.gpu_filter,
        experiments=ctx.experiments or None,
    )
