"""Internationalisation helpers for figs/ (tables + plots).

Usage:
    from fugue.figs.i18n import set_lang, tt, pt
    set_lang("en")          # call once before generating
    label = tt("col_model") # LaTeX table string
    label = pt("size_small")# matplotlib plot string
"""

from __future__ import annotations

_LANG: str = "es"


def set_lang(lang: str) -> None:
    global _LANG
    if lang not in ("es", "en"):
        raise ValueError(f"Unknown language {lang!r}. Use 'es' or 'en'.")
    _LANG = lang


def get_lang() -> str:
    return _LANG


# ── Table strings (LaTeX) ─────────────────────────────────────────────────────

_TABLE: dict[str, dict[str, str]] = {
    "es": {
        "babel_lang": "spanish",
        # Size group labels. The VRAM per job is not written here: it is
        # measured, and figs.sizes reads it out of the profiles.
        "size_small": r"Modelos peque\~{n}os",
        "size_medium": r"Modelos medianos",
        "size_large": r"Modelos grandes",
        "size_mixed": r"Modelos mixtos",
        # A multi-model experiment names its shape: it has no single
        # model or dataset, so these fill the three identity columns.
        "multi_model": "Multi-modelo",
        "multi_dataset": "Multi",
        # Column headers
        "col_exp": "Exp.",
        "col_model": "Modelo",
        "col_dataset": "Dataset",
        "col_type": "Tipo",
        "col_n": "$N$",
        "col_executor": "Ejecutor",
        "col_time": "Tiempo",
        # Compile labels
        "compile_yes": r"con compilaci\'{o}n de modelos",
        "compile_no": r"sin compilaci\'{o}n de modelos",
        # Merged table column-group headers (one row per executor; sin/con compile blocks)
        "header_no_compile": r"Sin \texttt{torch.compile}",
        "header_with_compile": r"Con \texttt{torch.compile}",
        # Caption templates for merged tables (with and without torch.compile in one table)
        "caption_base_merged": r"Comparaci\'{{o}}n de {exec_names} contra el \emph{{baseline}} secuencial"
        r" en experimentos de conjunto (\emph{{ensemble}}) y validaci\'{{o}}n cruzada (CV),"
        r" con y sin \texttt{{torch.compile}}.",
        "caption_hpo_merged": r"Comparaci\'{{o}}n de {exec_names} contra el \emph{{baseline}} secuencial"
        r" en experimentos HPO, con y sin \texttt{{torch.compile}}.{ray_note}",
        "caption_ray_note": "\n  En Ray se distingue por \\emph{trial scheduler}.",
        # Legend lines
        "legend_n": r"\textbf{$N$}: n\'{u}mero de \emph{jobs} del grupo.",
        "legend_t": r"\quad\textbf{Tiempo}\,(s): tiempo total del grupo.",
        "legend_u": r"\quad\textbf{$U$}\,(\%): utilizaci\'{o}n media del dispositivo GPU.",
        "legend_spd": r"\quad\textbf{Spd}\,$=T_{\text{base}}/T_{\text{ejec}}$.",
        "legend_vram": r"\quad\textbf{VRAM}\,(GB): pico de memoria de v\'{i}deo del grupo.",
        "legend_n_hpo": r"\textbf{$N$}: n\'{u}mero de \emph{trials} HPO.",
        # Series notes (HPO legend)
        "series_mp": r"\quad\textbf{MPS}: procesos paralelos con servicio CUDA MPS activo, \emph{scheduler} na\"{i}ve.",
        "series_fifo": r"\quad\textbf{FIFO}: Ray \emph{First In First Out}.",
        "series_asha": r"\quad\textbf{ASHA}: \emph{Asynchronous Successive Halving}.",
        "series_median": r"\quad\textbf{Median}: parada por mediana de curvas.",
        "series_hyperband": r"\quad\textbf{HB}: Hyperband.",
        # Conjunction used in caption phrases ("MPS y Ray")
        "and_connector": "y",
        # Ablation table strings
        "col_config": "Configuración",
        "col_branch": "Rama",
        "branch_trunk": "Tronco",
        "branch_streams": "Streams",
        "branch_compile": "Compile",
        "caption_ablation": r"Estudio de ablaci\'on de extensiones del Modelo Unificado en seis experimentos,"
        r" agrupados en heterog\'eneos (E16--E17), homog\'eneos estructurales"
        r" (E15, E12) y homog\'eneos puros (E06, E01)."
        r" Cada nodo del \'arbol activa su extensi\'on sobre las del nodo padre"
        r" (configuraciones incrementales).",
        "legend_spd_base": r"\quad\textbf{Spd}\,$=T_{\text{Baseline}}/T_{\text{config}}$: \emph{speedup} relativo al tiempo de la configuraci\'on \emph{Baseline}.",
        "ablation_heterogeneous": "Heterogéneos",
        "ablation_struct_homog": "Homogéneos estructurales",
        "ablation_pure_homog": "Homogéneos puros",
        "ablation_other": "Otros",
    },
    "en": {
        "babel_lang": "english",
        # Size group labels. The VRAM per job is not written here: it is
        # measured, and figs.sizes reads it out of the profiles.
        "size_small": r"Small models",
        "size_medium": r"Medium models",
        "size_large": r"Large models",
        "size_mixed": r"Mixed models",
        # A multi-model experiment names its shape: it has no single
        # model or dataset, so these fill the three identity columns.
        "multi_model": "Multi-model",
        "multi_dataset": "Multi",
        # Column headers
        "col_exp": "Exp.",
        "col_model": "Model",
        "col_dataset": "Dataset",
        "col_type": "Type",
        "col_n": "$N$",
        "col_executor": "Executor",
        "col_time": "Time",
        # Compile labels
        "compile_yes": "with model compilation",
        "compile_no": "without model compilation",
        # Merged table column-group headers
        "header_no_compile": r"Without \texttt{torch.compile}",
        "header_with_compile": r"With \texttt{torch.compile}",
        # Caption templates for merged tables
        "caption_base_merged": r"Comparison of {exec_names} against the sequential baseline"
        r" in ensemble and cross-validation (CV) experiments,"
        r" with and without \texttt{{torch.compile}}.",
        "caption_hpo_merged": r"Comparison of {exec_names} against the sequential baseline"
        r" in HPO experiments, with and without \texttt{{torch.compile}}.{ray_note}",
        "caption_ray_note": "\n  Ray results are broken down by \\emph{trial scheduler}.",
        # Legend lines
        "legend_n": r"\textbf{$N$}: number of \emph{jobs} in the group.",
        "legend_t": r"\quad\textbf{Time}\,(s): total wall-clock time.",
        "legend_u": r"\quad\textbf{$U$}\,(\%): mean GPU utilization.",
        "legend_spd": r"\quad\textbf{Spd}\,$=T_{\text{base}}/T_{\text{exec}}$.",
        "legend_vram": r"\quad\textbf{VRAM}\,(GB): peak video memory for the group.",
        "legend_n_hpo": r"\textbf{$N$}: number of HPO trials.",
        # Series notes (HPO legend)
        "series_mp": r"\quad\textbf{MPS}: parallel processes with CUDA MPS service active, na\"{i}ve scheduler.",
        "series_fifo": r"\quad\textbf{FIFO}: Ray \emph{First In First Out}.",
        "series_asha": r"\quad\textbf{ASHA}: \emph{Asynchronous Successive Halving}.",
        "series_median": r"\quad\textbf{Median}: median stopping.",
        "series_hyperband": r"\quad\textbf{HB}: Hyperband.",
        # Conjunction used in caption phrases ("MPS and Ray")
        "and_connector": "and",
        # Ablation table strings
        "col_config": "Configuration",
        "col_branch": "Branch",
        "branch_trunk": "Trunk",
        "branch_streams": "Streams",
        "branch_compile": "Compile",
        "caption_ablation": r"Unified model extension ablation study across six experiments,"
        r" grouped into heterogeneous (E16--E17), structurally homogeneous"
        r" (E15, E12) and purely homogeneous (E06, E01)."
        r" Each tree node activates its extension on top of the parent's"
        r" (incremental configurations).",
        "legend_spd_base": r"\quad\textbf{Spd}\,$=T_{\text{Baseline}}/T_{\text{config}}$: speedup relative to the Baseline configuration wall-clock time.",
        "ablation_heterogeneous": "Heterogeneous",
        "ablation_struct_homog": "Structurally homogeneous",
        "ablation_pure_homog": "Purely homogeneous",
        "ablation_other": "Other",
    },
}


def tt(key: str) -> str:
    """Return a LaTeX table string for the current language."""
    return _TABLE[_LANG][key]


def has_tt(key: str) -> bool:
    """Whether a LaTeX string is registered under this key.

    Asked before adding a per-series legend note: the series are read out of
    the executor registry, so a plugin's executor produces a key nobody wrote
    a note for. That is a series without a note, not a KeyError — and it is
    what the hardcoded list of five keys was standing in for.
    """
    return key in _TABLE[_LANG]


# ── Plot strings (matplotlib) ─────────────────────────────────────────────────

_PLOT: dict[str, dict[str, str]] = {
    "es": {
        "quality_xlabel": "Experimento",
        # Takes {sigmas}: the band width is BAND_SIGMAS, not a constant of the
        # text, and a translator has no reason to know what it is worth.
        "quality_band": "±{sigmas} sd del Baseline",
        "quality_acc_ylabel": "Δ accuracy vs. Baseline (pp)",
        "quality_loss_ylabel": "Δ pérdida vs. Baseline (%)",
        # Size / legend
        "size_small": "Modelos pequeños",
        "size_medium": "Modelos medianos",
        "size_large": "Modelos grandes",
        # What the marks mean — on the figure, not only in the caption
        "corner_better": "mejor en ambos ejes",
        # Executor labels. The registry holds the English name, since it is
        # core code and core code is English; the figures of a thesis in
        # Spanish need the Spanish one, and this is where that lives.
        "exec_unified_model": "Modelo Unificado",
        "evram_note": (
            "Cada punto es un experimento ejecutado con una estrategia ·  La línea gris une los "
            "puntos de un mismo experimento, sólo para poder seguirlos ·  En color pleno, los "
            "que ninguna otra estrategia del mismo experimento supera en ambas métricas"
        ),
        "scatter_note": (
            "Cada punto es un experimento ejecutado con una estrategia ·  La línea gris une los "
            "puntos de un mismo experimento, sólo para poder seguirlos ·  En color pleno, los "
            "que ninguna otra estrategia del mismo experimento supera en tiempo y ocupación"
        ),
        # Trade-off figures
        "tradeoff_xlabel": "Tiempo, relativo al Baseline",
        "tradeoff_ylabel": "Potencia media, relativa al Baseline",
        "tradeoff_note": (
            "Cada punto es un experimento ejecutado con una estrategia ·  Las diagonales son "
            "isocurvas de energía relativa, porque la energía es el producto de los dos ejes"
        ),
        "tradeoff_iso": "energía {level}",
        "vram_law_xlabel": "Jobs del grupo (K)",
        "vram_law_ylabel": "Pico de VRAM, relativo al Baseline",
        "vram_law_upper": "cada job paga su memoria entera",
        "vram_law_lower": "memoria de un solo job",
        "vram_law_note": (
            "El exponente ajustado dice dónde cae cada estrategia entre las dos referencias: "
            "K¹ es no compartir nada, K⁰ es que el grupo cueste lo que un job"
        ),
        "profile_time": "Tiempo, relativo al Baseline",
        "profile_vram": "Pico de VRAM, relativo al Baseline",
        "profile_ylabel": "Experimentos que alcanzan ese factor",
        "profile_note": (
            "Cada curva acumula los experimentos de la campaña: a la altura de 0.5× se lee en "
            "qué fracción de ellos la estrategia al menos redujo la métrica a la mitad"
        ),
        # Shared axis
        "xlabel_experiment": "Experimento",
        # Wall-clock
        "wallclock_ylabel": "Tiempo de ejecución (s)",
        # Throughput
        "throughput_ylabel": "Rendimiento (muestras/s)",
        # Energy
        "energy_ylabel": "Energía (J)",
        # Energy efficiency
        "energy_eff_ylabel": "Eficiencia energética (muestras/J)",
        # Speedup
        "speedup_ylabel": "Speedup (vs. Baseline)",
        # GPU utilization
        "gpu_util_ylabel": "Utilización GPU (%)",
        # VRAM
        "vram_ylabel": "VRAM pico (MB)",
        # Scatter
        "scatter_xlabel": "Utilización Media de GPU (%)",
        "scatter_ylabel": "Tiempo relativo al Baseline secuencial",
        # Energy vs VRAM
        "evram_xlabel": "Pico de VRAM, relativo al Baseline",
        "evram_ylabel": "Energía consumida, relativa al Baseline",
        "evram_baseline": "Baseline secuencial",
        # Ablation plots
        "ablation_throughput_ylabel": "Rendimiento (muestras/s)",
        "ablation_speedup_ylabel": "Speedup (vs. Baseline del Modelo Unificado)",
        "ablation_xlabel": "Configuraci\u00f3n",
        "ablation_heterogeneous": "Heterog\u00e9neos",
        "ablation_struct_homog": "Homog\u00e9neos estructurales",
        "ablation_pure_homog": "Homog\u00e9neos puros",
        "ablation_other": "Otros",
        "branch_trunk": "Tronco",
        "branch_streams": "Rama: Streams",
        "branch_compile": "Rama: Compile",
        # GPU footer label
    },
    "en": {
        "quality_xlabel": "Experiment",
        "quality_band": "±{sigmas} sd of Baseline",
        "quality_acc_ylabel": "Δ accuracy vs. Baseline (pp)",
        "quality_loss_ylabel": "Δ loss vs. Baseline (%)",
        # Size / legend
        "size_small": "Small models",
        "size_medium": "Medium models",
        "size_large": "Large models",
        # What the marks mean — on the figure, not only in the caption
        "corner_better": "better on both axes",
        "exec_unified_model": "Unified Model",
        "evram_note": (
            "Each point is one experiment run with one strategy ·  The grey line joins the "
            "points of one experiment, only so they can be followed ·  In full colour, those no "
            "other strategy of the same experiment beats on both metrics"
        ),
        "scatter_note": (
            "Each point is one experiment run with one strategy ·  The grey line joins the "
            "points of one experiment, only so they can be followed ·  In full colour, those no "
            "other strategy of the same experiment beats on time and occupancy"
        ),
        # Trade-off figures
        "tradeoff_xlabel": "Time, relative to the Baseline",
        "tradeoff_ylabel": "Average power, relative to the Baseline",
        "tradeoff_note": (
            "Each point is one experiment run with one strategy ·  The diagonals are isocurves "
            "of relative energy, since energy is the product of the two axes"
        ),
        "tradeoff_iso": "energy {level}",
        "vram_law_xlabel": "Jobs in the group (K)",
        "vram_law_ylabel": "Peak VRAM, relative to the Baseline",
        "vram_law_upper": "every job pays its own memory",
        "vram_law_lower": "the memory of a single job",
        "vram_law_note": (
            "The fitted exponent says where each strategy falls between the two references: "
            "K¹ is sharing nothing, K⁰ is a group that costs what one job costs"
        ),
        "profile_time": "Time, relative to the Baseline",
        "profile_vram": "Peak VRAM, relative to the Baseline",
        "profile_ylabel": "Experiments reaching that factor",
        "profile_note": (
            "Each curve accumulates the experiments of the campaign: at 0.5× it reads as the "
            "share of them where the strategy at least halved the metric"
        ),
        # Shared axis
        "xlabel_experiment": "Experiment",
        # Wall-clock
        "wallclock_ylabel": "Wall-clock time (s)",
        # Throughput
        "throughput_ylabel": "Throughput (samples/s)",
        # Energy
        "energy_ylabel": "Energy (J)",
        # Energy efficiency
        "energy_eff_ylabel": "Energy Efficiency (samples/J)",
        # Speedup
        "speedup_ylabel": "Speedup (vs Baseline)",
        # GPU utilization
        "gpu_util_ylabel": "GPU Utilization (%)",
        # VRAM
        "vram_ylabel": "Peak VRAM (MB)",
        # Scatter
        "scatter_xlabel": "Mean GPU Utilization (%)",
        "scatter_ylabel": "Time relative to the sequential Baseline",
        # Energy vs VRAM
        "evram_xlabel": "Peak VRAM, relative to the Baseline",
        "evram_ylabel": "Energy consumed, relative to the Baseline",
        "evram_baseline": "Sequential baseline",
        # Ablation plots
        "ablation_throughput_ylabel": "Throughput (samples/s)",
        "ablation_speedup_ylabel": "Speedup (vs. Unified Model Baseline)",
        "ablation_xlabel": "Configuration",
        "ablation_heterogeneous": "Heterogeneous",
        "ablation_struct_homog": "Structurally homogeneous",
        "ablation_pure_homog": "Purely homogeneous",
        "ablation_other": "Other",
        "branch_trunk": "Trunk",
        "branch_streams": "Branch: Streams",
        "branch_compile": "Branch: Compile",
        # GPU footer label
    },
}


def pt(key: str, default: str | None = None) -> str:
    """Return a matplotlib plot string for the current language.

    A missing key raises, which is what catches a figure asking for a string
    nobody wrote. ``default`` opts out of that for the keys that are genuinely
    optional — the per-executor names, where an executor registered by a plugin
    has no entry here and keeps the label it registered.
    """
    try:
        return _PLOT[_LANG][key]
    except KeyError:
        if default is None:
            raise
        return default
