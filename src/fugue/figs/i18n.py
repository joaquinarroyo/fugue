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
        "col_size": "Tam.",
        "col_compile": "Compilado",
        "compile_no_mark": r"$\times$",
        "compile_yes_mark": r"$\checkmark$",
        "col_n": "$K$",
        "col_executor": "Estrategia",
        "col_time": "Tiempo",
        "col_eff": "Ef.",
        "col_thr": "Thr.",
        "unit_thr": r"(m/s)",
        # The unit rides in the header, next to the column it qualifies, the way
        # ``Tiempo\,(s)`` does. Samples over joules, not joules: the column is a
        # rate, and ``(J)`` would name the denominator as if it were the value.
        "unit_eff": r"(m/J)",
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
        "legend_n": r"\textbf{$K$}: n\'{u}mero de \emph{jobs} del grupo.",
        "legend_t": r"\quad\textbf{Tiempo}\,(s): del grupo completo.",
        "legend_u": r"\quad\textbf{$U$}\,(\%): utilizaci\'{o}n media del dispositivo.",
        "legend_eff": r"\quad\textbf{Ef.}\,(m/J): muestras procesadas sobre energ\'{i}a consumida.",
        "legend_spd": r"\quad\textbf{Spd}\,$=T_{\text{base}}/T_{\text{ejec}}$, con"
        r" $T_{\text{base}}$ el secuencial \textbf{sin} compilar en las dos filas, de"
        r" modo que un n\'{u}mero mayor siempre es menos tiempo."
        r"\quad Resaltada, la de menor tiempo del experimento.",
        "legend_vram": r"\quad\textbf{VRAM}\,(GB): pico de memoria de v\'{i}deo del grupo.",
        "legend_n_hpo": r"\textbf{$K$}: n\'{u}mero de \emph{trials} HPO."
        r"\quad\textbf{Thr.}\,(m/s): miles de muestras por segundo.",
        # Series notes (HPO legend)
        "series_mp": r"\quad\textbf{MPS}: \emph{scheduler} na\"{i}ve.",
        "series_fifo": r"\quad\textbf{FIFO}: \emph{First In First Out}, sin poda.",
        "series_asha": r"\quad\textbf{ASHA}: \emph{Asynchronous Successive Halving}.",
        "series_median": r"\quad\textbf{Median}: parada por mediana.",
        "series_hyperband": r"\quad\textbf{HB}: Hyperband.",
        # Conjunction used in caption phrases ("MPS y Ray")
        "and_connector": "y",
        # Feature-sweep table strings. The caption is a template: the executor
        # that declares the sweep, how many experiments were swept, and the
        # families that turned up, rather than six ids and three families that
        # a second campaign would not have.
        "col_config": "Configuración",
        "caption_sweep": r"Barrido de configuraciones del {executor} en {n} experimentos,"
        r" agrupados en {groups}."
        r" Cada nodo del \'arbol activa su extensi\'on sobre las del nodo padre"
        r" (configuraciones incrementales).",
        # ``{rung}`` is substituted textually (see ``gen_features._spd_legend``):
        # every other brace here is LaTeX's, so ``format`` cannot be used. It
        # names the rung the speedup is measured against, which is the sweep's
        # first one and not the word "Baseline".
        "legend_spd_base": r"\quad\textbf{Spd}\,$=T_{\text{{rung}}}/T_{\text{config}}$: \emph{speedup} relativo al tiempo de la configuraci\'on \emph{{rung}}.",
        # What an experiment's jobs have in common, which is the axis the
        # sweep figures group by. Derived from the workload, not from a list
        # of ids, so they are not the ablation's strings any more.
        "family_heterogeneous": "Heterogéneos",
        "family_struct_homog": "Homogéneos estructurales",
        "family_pure_homog": "Homogéneos puros",
        "family_other": "Otros",
        # Aggregate tables, one per dimension. The workload names themselves
        # are plot strings (``pt``), because the facet titles need them too and
        # one spelling is enough.
        "col_all": "Todos",
        "caption_summary_speedup": r"\emph{Speedup} agregado por estrategia:"
        r" media geom\'{e}trica sobre los quince experimentos y sobre cada tipo"
        r" de carga.",
        "caption_summary_energy": r"Energ\'{i}a consumida por estrategia, relativa"
        r" al \emph{baseline} secuencial sin compilar: media geom\'{e}trica sobre"
        r" los quince experimentos y sobre cada tipo de carga.",
        "caption_summary_vram": r"Pico de VRAM por estrategia, relativo al"
        r" \emph{baseline} secuencial sin compilar: media geom\'{e}trica sobre los"
        r" quince experimentos y sobre cada tipo de carga.",
        "caption_summary_util": r"Utilizaci\'{o}n media de GPU por estrategia:"
        r" mediana sobre los quince experimentos y sobre cada tipo de carga.",
        "legend_summary_speedup": r"Media geom\'{e}trica del \emph{speedup} contra"
        r" el \emph{baseline} secuencial \textbf{sin} compilar. Mayor es mejor;"
        r" resaltado el mejor de cada columna.",
        "legend_summary_energy": r"Media geom\'{e}trica de la energ\'{i}a consumida"
        r" sobre la del \emph{baseline} secuencial \textbf{sin} compilar."
        r" \textbf{Menor es mejor}; resaltado el mejor de cada columna.",
        "legend_summary_vram": r"Media geom\'{e}trica del pico de VRAM sobre el del"
        r" \emph{baseline} secuencial \textbf{sin} compilar. \textbf{Menor es"
        r" mejor}; resaltado el mejor de cada columna.",
        "legend_summary_util": r"Mediana de la utilizaci\'{o}n media del"
        r" dispositivo. Sin resaltado: la utilizaci\'{o}n no ordena"
        r" estrategias, de modo que ninguna columna tiene una mejor.",
        "legend_ray_rows": r"Ray aparece dos veces: bajo FIFO, la \'{u}nica fila"
        r" comparable a igual trabajo, y bajo el planificador m\'{a}s r\'{a}pido"
        r" de cada experimento, que poda y por lo tanto no lo es.",
        # Pruning-cost table
        "caption_pruning": r"Costo en calidad de podar, comparado entre los"
        r" planificadores de Ray: \emph{accuracy} de la mejor"
        r" configuraci\'{o}n hallada.",
        "legend_pruning": r"Absoluta (\%) para FIFO, y en puntos porcentuales"
        r" contra FIFO para el resto. Es una comparaci\'{o}n interna a Ray, la"
        r" \'{u}nica donde todo lo dem\'{a}s queda fijo, y por eso no entra en el"
        r" an\'{a}lisis de invariancia, que exige igual trabajo. Sin"
        r" \texttt{torch.compile}.",
        # Integral (synthesis) table
        "col_integral_energy": "Energ.",
        "integral_row_mp": "MPS",
        "integral_row_ray_fifo": "Ray (FIFO)",
        "integral_row_ray_best": "Ray (mejor plan.)",
        "integral_row_unified_model": "Modelo Unificado",
        "caption_integral": r"S\'{i}ntesis por estrategia sobre E01--E15, en las"
        r" dos configuraciones de compilaci\'{o}n.",
        "legend_integral": r"Cada celda es la \textbf{mediana} y, entre"
        r" corchetes, el rango m\'{i}nimo--m\'{a}ximo sobre los experimentos."
        r" \emph{Spd}, energ\'{i}a y VRAM son relativas al \emph{baseline}"
        r" secuencial \textbf{sin} compilar de cada experimento."
        r"\quad La mediana, y no la media geom\'{e}trica con que se resume el"
        r" \emph{speedup} agregado, porque la distribuci\'{o}n del Modelo"
        r" Unificado es fuertemente asim\'{e}trica y la geom\'{e}trica la resume"
        r" peor.\quad Ray aparece dos veces: bajo FIFO, la \'{u}nica fila"
        r" comparable a igual trabajo, y bajo el planificador m\'{a}s r\'{a}pido"
        r" de cada experimento, que poda y por lo tanto no lo es.",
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
        "col_size": "Size",
        "col_compile": "Compiled",
        "compile_no_mark": r"$\times$",
        "compile_yes_mark": r"$\checkmark$",
        "col_n": "$K$",
        "col_executor": "Executor",
        "col_time": "Time",
        "col_eff": "Eff.",
        "col_thr": "Thr.",
        "unit_thr": r"(s/s)",
        "unit_eff": r"(s/J)",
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
        "legend_n": r"\textbf{$K$}: number of \emph{jobs} in the group.",
        "legend_t": r"\quad\textbf{Time}\,(s): total wall-clock time.",
        "legend_u": r"\quad\textbf{$U$}\,(\%): mean GPU utilization.",
        "legend_eff": r"\quad\textbf{Eff.}: the group's energy efficiency, samples processed over energy consumed.",
        "legend_spd": r"\quad\textbf{Spd}\,$=T_{\text{base}}/T_{\text{exec}}$, where"
        r" $T_{\text{base}}$ is the sequential baseline that did \textbf{not}"
        r" compile, in both rows of each executor, so the two read on one scale"
        r" and a larger number always means less time."
        r"\quad The highlighted cell is the experiment's fastest ---one only,"
        r" across both configurations.",
        "legend_vram": r"\quad\textbf{VRAM}\,(GB): peak video memory for the group.",
        "legend_n_hpo": r"\textbf{$K$}: number of HPO trials.",
        # Series notes (HPO legend)
        "series_mp": r"\quad\textbf{MPS}: parallel processes with CUDA MPS service active, na\"{i}ve scheduler.",
        "series_fifo": r"\quad\textbf{FIFO}: Ray \emph{First In First Out}.",
        "series_asha": r"\quad\textbf{ASHA}: \emph{Asynchronous Successive Halving}.",
        "series_median": r"\quad\textbf{Median}: median stopping.",
        "series_hyperband": r"\quad\textbf{HB}: Hyperband.",
        # Conjunction used in caption phrases ("MPS and Ray")
        "and_connector": "and",
        # Feature-sweep table strings
        "col_config": "Configuration",
        "caption_sweep": r"Configuration sweep of the {executor} across {n} experiments,"
        r" grouped into {groups}."
        r" Each tree node activates its extension on top of the parent's"
        r" (incremental configurations).",
        "legend_spd_base": r"\quad\textbf{Spd}\,$=T_{\text{{rung}}}/T_{\text{config}}$: speedup relative to the {rung} configuration wall-clock time.",
        "family_heterogeneous": "Heterogeneous",
        "family_struct_homog": "Structurally homogeneous",
        "family_pure_homog": "Purely homogeneous",
        "family_other": "Other",
        # Aggregate tables, one per dimension. The workload names themselves
        # are plot strings (``pt``).
        "col_all": "All",
        "caption_summary_speedup": r"Aggregate speedup per strategy: geometric"
        r" mean over the fifteen experiments and over each workload type.",
        "caption_summary_energy": r"Energy consumed per strategy, relative to the"
        r" sequential baseline that did not compile: geometric mean over the"
        r" fifteen experiments and over each workload type.",
        "caption_summary_vram": r"Peak VRAM per strategy, relative to the"
        r" sequential baseline that did not compile: geometric mean over the"
        r" fifteen experiments and over each workload type.",
        "caption_summary_util": r"Mean GPU utilisation per strategy: median over"
        r" the fifteen experiments and over each workload type.",
        "legend_summary_speedup": r"Geometric mean of the speedup against the"
        r" sequential baseline that did \textbf{not} compile. Higher is better;"
        r" the best of each column highlighted.",
        "legend_summary_energy": r"Geometric mean of the energy consumed over that"
        r" of the sequential baseline that did \textbf{not} compile."
        r" \textbf{Lower is better}; the best of each column highlighted.",
        "legend_summary_vram": r"Geometric mean of the peak VRAM over that of the"
        r" sequential baseline that did \textbf{not} compile. \textbf{Lower is"
        r" better}; the best of each column highlighted.",
        "legend_summary_util": r"Median of the mean device utilisation. Nothing"
        r" is highlighted: utilisation does not rank strategies, so no column"
        r" has a best.",
        "legend_ray_rows": r"Ray appears twice: under FIFO, the only row"
        r" comparable at equal work, and under each experiment's fastest"
        r" scheduler, which prunes and therefore is not.",
        # Pruning-cost table
        "caption_pruning": r"What pruning costs in quality, compared across"
        r" Ray's schedulers: accuracy of the best configuration found.",
        "legend_pruning": r"Absolute (\%) for FIFO, and in percentage points"
        r" against FIFO for the rest. It is a comparison held inside Ray, the"
        r" only one where everything else is fixed, and so it does not enter"
        r" the invariance analysis, which requires equal work. Without"
        r" \texttt{torch.compile}.",
        # Integral (synthesis) table
        "col_integral_energy": "Energy",
        "integral_row_mp": "MPS",
        "integral_row_ray_fifo": "Ray (FIFO)",
        "integral_row_ray_best": "Ray (best sched.)",
        "integral_row_unified_model": "Unified Model",
        "caption_integral": r"Synthesis per strategy over E01--E15, in both"
        r" compile configurations.",
        "legend_integral": r"Each cell is the \textbf{median} and, in brackets,"
        r" the min--max range over the experiments. Spd, energy and VRAM are"
        r" relative to each experiment's sequential baseline that did"
        r" \textbf{not} compile.\quad The median, and not the geometric mean the"
        r" aggregate speedup uses, because the Unified Model's distribution is"
        r" strongly asymmetric and the geometric mean summarises it worse."
        r"\quad Ray appears twice: under FIFO, the only row comparable at equal"
        r" work, and under each experiment's fastest scheduler, which prunes and"
        r" therefore is not.",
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
        # Workload types, as a figure's facet title. The abbreviations the
        # tables use for the same values live in gen_tables.TYPE_NAMES: a
        # column header has three characters and a title has a line.
        "workload_ensemble": "Ensamble",
        "workload_cv": "Validación cruzada",
        "workload_hpo": "Búsqueda de hiperparámetros",
        "workload_multi_model": "Multi-modelo",
        # What the marks mean — on the figure, not only in the caption
        # Executor labels. The registry holds the English name, since it is
        # core code and core code is English; the figures of a thesis in
        # Spanish need the Spanish one, and this is where that lives.
        "exec_unified_model": "Modelo Unificado",
        # Trade-off figures
        "tradeoff_xlabel": "Tiempo, relativo al Baseline",
        "tradeoff_ylabel": "Potencia media, relativa al Baseline",
        "tradeoff_iso": "energía {level}",
        "vram_law_xlabel": "Jobs del grupo (K)",
        "vram_law_ylabel": "Pico de VRAM, relativo al Baseline",
        "time_law_ylabel": "Speedup, relativo al Baseline",
        "energy_law_ylabel": "Eficiencia energética, relativa al Baseline",
        "energy_law_upper": "escala proporcional al grupo",
        "energy_law_lower": "no escala con el grupo",
        "vram_law_upper": "cada job paga su memoria entera",
        "vram_law_lower": "memoria de un solo job",
        "time_law_upper": "escala proporcional al grupo",
        "time_law_lower": "no escala con el grupo",
        "profile_time": "Tiempo, relativo al Baseline",
        "profile_vram": "Pico de VRAM, relativo al Baseline",
        "profile_ylabel": "Corridas que alcanzan el factor",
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
        "energy_eff_rel_ylabel": "Eficiencia energética, relativa al Baseline",
        # Speedup
        "speedup_ylabel": "Speedup (vs. Baseline)",
        # The compile factor, as a ratio against how long there is to amortise
        # it. Which side of 1 means what is the caption's business.
        "compile_effect_ylabel": "Tiempo compilando / tiempo sin compilar",
        "compile_effect_xlabel": "Duración del experimento (Baseline secuencial, sin compilar)",
        "compile_effect_key": "{name}  ({breakeven} s)",
        "compile_effect_law": "ley común de amortización",
        "compile_effect_even": "compilar no cambia nada",
        # The two levels of the factor, as the key of a bar figure names them.
        "compile_off": "sin compilar",
        "compile_on": "compilando",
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
        "evram_baseline": "Baseline",
        # Feature-sweep plots, keyed on no sweep in particular: whoever
        # declares a ladder is drawn with these. The speedup is a template
        # because what it is measured against is the sweep's first rung, of
        # the executor that declared it, and the key it replaces spelled
        # "Baseline del Modelo Unificado" into the string.
        "sweep_throughput_ylabel": "Rendimiento (muestras/s)",
        "sweep_speedup_ylabel": "Speedup (vs. {rung} del {executor})",
        "family_heterogeneous": "Heterog\u00e9neos",
        "family_struct_homog": "Homog\u00e9neos estructurales",
        "family_pure_homog": "Homog\u00e9neos puros",
        "family_other": "Otros",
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
        # Workload types, as a figure's facet title. The abbreviations the
        # tables use for the same values live in gen_tables.TYPE_NAMES.
        "workload_ensemble": "Ensemble",
        "workload_cv": "Cross-validation",
        "workload_hpo": "Hyperparameter search",
        "workload_multi_model": "Multi-model",
        # What the marks mean — on the figure, not only in the caption
        "exec_unified_model": "Unified Model",
        # Trade-off figures
        "tradeoff_xlabel": "Time, relative to the Baseline",
        "tradeoff_ylabel": "Average power, relative to the Baseline",
        "tradeoff_iso": "energy {level}",
        "vram_law_xlabel": "Jobs in the group (K)",
        "vram_law_ylabel": "Peak VRAM, relative to the Baseline",
        "time_law_ylabel": "Speedup, relative to the Baseline",
        "energy_law_ylabel": "Energy efficiency, relative to the Baseline",
        "energy_law_upper": "scales with the group",
        "energy_law_lower": "does not scale with the group",
        "vram_law_upper": "every job pays its own memory",
        "vram_law_lower": "the memory of a single job",
        "time_law_upper": "scales with the group",
        "time_law_lower": "does not scale with the group",
        "profile_time": "Time, relative to the Baseline",
        "profile_vram": "Peak VRAM, relative to the Baseline",
        "profile_ylabel": "Runs reaching the factor",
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
        "energy_eff_rel_ylabel": "Energy efficiency, relative to the Baseline",
        # Speedup
        "speedup_ylabel": "Speedup (vs Baseline)",
        # The compile factor, as a ratio against how long there is to amortise
        # it. Which side of 1 means what is the caption's business.
        "compile_effect_ylabel": "Time compiling / time without compiling",
        "compile_effect_xlabel": "Experiment length (sequential Baseline, not compiled)",
        "compile_effect_key": "{name}  ({breakeven} s)",
        "compile_effect_law": "common amortisation law",
        "compile_effect_even": "compiling changes nothing",
        # The two levels of the factor, as the key of a bar figure names them.
        "compile_off": "not compiled",
        "compile_on": "compiled",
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
        "evram_baseline": "Baseline",
        # Feature-sweep plots
        "sweep_throughput_ylabel": "Throughput (samples/s)",
        "sweep_speedup_ylabel": "Speedup (vs. {executor} {rung})",
        "family_heterogeneous": "Heterogeneous",
        "family_struct_homog": "Structurally homogeneous",
        "family_pure_homog": "Purely homogeneous",
        "family_other": "Other",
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
