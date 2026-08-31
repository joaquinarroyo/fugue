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
        # Size group labels — base table
        "size_small_base": r"Modelos peque\~{n}os  ($<100$\,MB/\emph{job})",
        "size_medium_base": r"Modelos medianos  ($\approx\!230$\,MB/\emph{job})",
        "size_large_base": r"Modelos grandes   ($\approx\!450$\,MB/\emph{job})",
        # Size group labels — HPO table
        "size_small_hpo": r"Modelos peque\~{n}os  ($<100$\,MB/\emph{job})",
        "size_medium_hpo": r"Modelos medianos  ($\approx\!230$\,MB/\emph{job})",
        "size_large_hpo": r"Modelos grandes   ($\approx\!450$\,MB/\emph{job})",
        "size_mixed_base": r"Modelos mixtos",
        "size_mixed_hpo": r"Modelos mixtos",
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
        "caption_base_merged": r"Comparaci\'{{o}}n de {exec_names} contra el baseline secuencial"
        r" en experimentos de conjunto (\emph{{ensemble}}) y validaci\'{{o}}n cruzada (CV),"
        r" con y sin \texttt{{torch.compile}}.",
        "caption_hpo_merged": r"Comparaci\'{{o}}n de {exec_names} contra el baseline secuencial"
        r" en experimentos HPO, con y sin \texttt{{torch.compile}}.{ray_note}",
        "caption_ray_note": "\n  En Ray se distingue por \\emph{trial scheduler}.",
        # Legend lines
        "legend_n": r"\textbf{$N$}: n\'{u}mero de \emph{jobs} del grupo.",
        "legend_t": r"\quad\textbf{Tiempo}\,(s): tiempo total del grupo.",
        "legend_u": r"\quad\textbf{$U$}\,(\%): utilizaci\'{o}n media del dispositivo GPU.",
        "legend_spd": r"\quad\textbf{Spd}\,$=T_{\text{base}}/T_{\text{ejec}}$.",
        "legend_vram": r"\quad\textbf{VRAM}\,(GB): pico de memoria de v\'{i}deo del grupo.",
        "legend_n_hpo": r"\textbf{$N$}: n\'{u}mero de trials HPO.",
        # Series notes (HPO legend)
        "series_mps": r"\quad\textbf{MPS}: procesos paralelos con servicio CUDA MPS activo, scheduler na\"{i}ve.",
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
        "legend_spd_base": r"\quad\textbf{Spd}\,$=T_{\text{Baseline}}/T_{\text{config}}$: speedup relativo al tiempo de la configuraci\'on Baseline.",
        "ablation_heterogeneous": "Heterogéneos",
        "ablation_struct_homog": "Homogéneos estructurales",
        "ablation_pure_homog": "Homogéneos puros",
        "ablation_other": "Otros",
    },
    "en": {
        "babel_lang": "english",
        # Size group labels — base table
        "size_small_base": r"Small models  ($<100$\,MB/\emph{job})",
        "size_medium_base": r"Medium models  ($\approx\!230$\,MB/\emph{job})",
        "size_large_base": r"Large models   ($\approx\!450$\,MB/\emph{job})",
        # Size group labels — HPO table
        "size_small_hpo": r"Small models  ($<100$\,MB/\emph{job})",
        "size_medium_hpo": r"Medium models  ($\approx\!230$\,MB/\emph{job})",
        "size_large_hpo": r"Large models   ($\approx\!450$\,MB/\emph{job})",
        "size_mixed_base": r"Mixed models",
        "size_mixed_hpo": r"Mixed models",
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
        "series_mps": r"\quad\textbf{MPS}: parallel processes with CUDA MPS service active, na\"{i}ve scheduler.",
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


# ── Plot strings (matplotlib) ─────────────────────────────────────────────────

_PLOT: dict[str, dict[str, str]] = {
    "es": {
        "quality_xlabel": "Experimento",
        # Takes {sigmas}: the band width is BAND_SIGMAS, not a constant of the
        # text, and a translator has no reason to know what it is worth.
        "quality_band": "±{sigmas} sd del Baseline",
        "quality_acc_ylabel": "Δ accuracy vs. Baseline (pp)",
        "quality_acc_title": "Invariancia de la calidad frente a la ejecución secuencial",
        "quality_loss_ylabel": "Δ pérdida vs. Baseline (%)",
        "quality_loss_title": "Invariancia de la pérdida de validación (cambio relativo)",
        # Size / legend
        "size_small": "Modelos pequeños  (<100 MB/job)",
        "size_medium": "Modelos medianos  (~230 MB/job)",
        "size_large": "Modelos grandes   (~450 MB/job)",
        "size_legend_header": "Tamaño de modelo (VRAM/job)",
        "executor_legend_header": "Ejecutor",
        # Shared axis
        "xlabel_experiment": "Experimento",
        # Wall-clock
        "wallclock_ylabel": "Tiempo de ejecución (s)",
        "wallclock_title": "Tiempo Total de Ejecución por Ejecutor",
        # Throughput
        "throughput_ylabel": "Rendimiento (muestras/s)",
        "throughput_title": "Rendimiento del Grupo por Ejecutor",
        # Energy
        "energy_ylabel": "Energía (J)",
        "energy_title": "Consumo Energético por Ejecutor",
        # Energy efficiency
        "energy_eff_ylabel": "Eficiencia energética (muestras/J)",
        "energy_eff_title": "Eficiencia Energética por Ejecutor",
        # Speedup
        "speedup_ylabel": "Speedup (vs. Baseline)",
        "speedup_title": "Speedup Relativo al Baseline",
        # GPU utilization
        "gpu_util_ylabel": "Utilización GPU (%)",
        "gpu_util_title": (
            "Utilización Media de GPU por Ejecutor\n"
            "(baseline: promedio por job ponderado en tiempo; mp/ray: monitor del dispositivo)"
        ),
        # VRAM
        "vram_ylabel": "VRAM pico (MB)",
        "vram_title": (
            "VRAM Pico por Ejecutor\n"
            "(baseline: máx por job; mp/ray: pico global del dispositivo durante el grupo)"
        ),
        # Scatter
        "scatter_xlabel": "Utilización Media de GPU (%)",
        "scatter_ylabel": "Tiempo relativo al Baseline secuencial",
        "scatter_title": (
            "Tiempo obtenido vs. ocupación temporal de la GPU\n"
            "El eje vertical es el resultado; el horizontal, lo que costó en ocupación"
        ),
        "scatter_ideal": "Mejor: abajo\ny, a igual altura, a la izquierda",
        # Energy vs VRAM
        "evram_xlabel": "Pico de VRAM, relativo al Baseline",
        "evram_ylabel": "Energía consumida, relativa al Baseline",
        "evram_title": (
            "Costo en memoria vs. costo en energía\n"
            "Ideal: abajo-izquierda  (menos VRAM + menos energía que el Baseline)"
        ),
        "evram_baseline": "Baseline secuencial",
        # Ablation plots
        "ablation_throughput_ylabel": "Rendimiento (muestras/s)",
        "ablation_throughput_title": "Rendimiento por Configuraci\u00f3n del Modelo Unificado",
        "ablation_speedup_ylabel": "Speedup (vs. Baseline del Modelo Unificado)",
        "ablation_speedup_title": "Ablaci\u00f3n del Modelo Unificado \u2014 Ramas de extensiones",
        "ablation_xlabel": "Configuraci\u00f3n",
        "ablation_heterogeneous": "Heterog\u00e9neos",
        "ablation_struct_homog": "Homog\u00e9neos estructurales",
        "ablation_pure_homog": "Homog\u00e9neos puros",
        "ablation_other": "Otros",
        "branch_trunk": "Tronco",
        "branch_streams": "Rama: Streams",
        "branch_compile": "Rama: Compile",
        # GPU footer label
        "gpu_label": "en GPU {name}",
    },
    "en": {
        "quality_xlabel": "Experiment",
        "quality_band": "±{sigmas} sd of Baseline",
        "quality_acc_ylabel": "Δ accuracy vs. Baseline (pp)",
        "quality_acc_title": "Quality is invariant to concurrent execution",
        "quality_loss_ylabel": "Δ loss vs. Baseline (%)",
        "quality_loss_title": "Validation loss is invariant (relative change)",
        # Size / legend
        "size_small": "Small models  (<100 MB/job)",
        "size_medium": "Medium models  (~230 MB/job)",
        "size_large": "Large models   (~450 MB/job)",
        "size_legend_header": "Model size (VRAM/job)",
        "executor_legend_header": "Executor",
        # Shared axis
        "xlabel_experiment": "Experiment",
        # Wall-clock
        "wallclock_ylabel": "Wall-clock time (s)",
        "wallclock_title": "Total Wall-Clock Time by Executor",
        # Throughput
        "throughput_ylabel": "Throughput (samples/s)",
        "throughput_title": "Group Throughput by Executor",
        # Energy
        "energy_ylabel": "Energy (J)",
        "energy_title": "Energy Consumption by Executor",
        # Energy efficiency
        "energy_eff_ylabel": "Energy Efficiency (samples/J)",
        "energy_eff_title": "Energy Efficiency by Executor",
        # Speedup
        "speedup_ylabel": "Speedup (vs Baseline)",
        "speedup_title": "Speedup Relative to Baseline",
        # GPU utilization
        "gpu_util_ylabel": "GPU Utilization (%)",
        "gpu_util_title": (
            "Mean GPU Utilization by Executor\n"
            "(seq: time-weighted avg of per-job monitoring; mp/ray: device-level group monitor)"
        ),
        # VRAM
        "vram_ylabel": "Peak VRAM (MB)",
        "vram_title": (
            "Peak VRAM by Executor\n"
            "(seq: per-job max; mp/ray: device-wide peak across all parallel jobs)"
        ),
        # Scatter
        "scatter_xlabel": "Mean GPU Utilization (%)",
        "scatter_ylabel": "Time relative to the sequential Baseline",
        "scatter_title": (
            "Time achieved vs. temporal occupancy of the GPU\n"
            "The vertical axis is the result; the horizontal, what it cost in occupancy"
        ),
        "scatter_ideal": "Better: lower\nand, at equal height, further left",
        # Energy vs VRAM
        "evram_xlabel": "Peak VRAM, relative to the Baseline",
        "evram_ylabel": "Energy consumed, relative to the Baseline",
        "evram_title": (
            "Memory cost vs. energy cost\n"
            "Ideal: bottom-left  (less VRAM + less energy than the Baseline)"
        ),
        "evram_baseline": "Sequential baseline",
        # Ablation plots
        "ablation_throughput_ylabel": "Throughput (samples/s)",
        "ablation_throughput_title": "Throughput by Unified Model Configuration",
        "ablation_speedup_ylabel": "Speedup (vs. Unified Model Baseline)",
        "ablation_speedup_title": "Unified Model Ablation — Extension Branches",
        "ablation_xlabel": "Configuration",
        "ablation_heterogeneous": "Heterogeneous",
        "ablation_struct_homog": "Structurally homogeneous",
        "ablation_pure_homog": "Purely homogeneous",
        "ablation_other": "Other",
        "branch_trunk": "Trunk",
        "branch_streams": "Branch: Streams",
        "branch_compile": "Branch: Compile",
        # GPU footer label
        "gpu_label": "on GPU {name}",
    },
}


def pt(key: str) -> str:
    """Return a matplotlib plot string for the current language."""
    return _PLOT[_LANG][key]
