"""Internationalisation helpers for figs/ (tables + plots).

Usage:
    from figs.i18n import set_lang, tt, pt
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
        "babel_lang":      "spanish",
        # Size group labels — base table
        "size_small_base": r"Modelos peque\~{n}os  (MLP / SimpleCNN / MobileNetV3-S,  $<100$\,MB/\emph{job})",
        "size_medium_base":r"Modelos medianos  (ResNet-18,  $\approx\!230$\,MB/\emph{job})",
        "size_large_base": r"Modelos grandes   (ResNet-50,  $\approx\!450$\,MB/\emph{job})",
        # Size group labels — HPO table
        "size_small_hpo":  r"Modelos peque\~{n}os  (SimpleCNN / MobileNetV3-S,  $<100$\,MB/\emph{job})",
        "size_medium_hpo": r"Modelos medianos  (ResNet-18,  $\approx\!230$\,MB/\emph{job})",
        "size_large_hpo":  r"Modelos grandes   (ResNet-50,  $\approx\!450$\,MB/\emph{job})",
        # Column headers
        "col_exp":     "Exp.",
        "col_model":   "Modelo",
        "col_dataset": "Dataset",
        "col_type":    "Tipo",
        "col_n":       "$N$",
        # Compile labels
        "compile_yes": r"con compilaci\'{o}n de modelos",
        "compile_no":  r"sin compilaci\'{o}n de modelos",
        # Caption templates (use .format(exec_names=..., cmp_lbl=..., ray_note=...))
        "caption_base":
            r"Comparaci\'{{o}}n de {exec_names} contra el baseline secuencial"
            r" en experimentos de conjunto (\emph{{ensemble}}) y validaci\'{{o}}n cruzada (CV),"
            r" {cmp_lbl}.",
        "caption_hpo":
            r"Comparaci\'{{o}}n de {exec_names} contra el baseline secuencial"
            r" en experimentos HPO, {cmp_lbl}.{ray_note}",
        "caption_ray_note":
            "\n  En Ray se distingue por \\emph{trial scheduler}.",
        # Legend lines
        "legend_n":     r"\textbf{$N$}: n\'{u}mero de \emph{jobs} del grupo.",
        "legend_t":     r"\quad\textbf{$T$}\,(s): tiempo total del grupo.",
        "legend_u":     r"\quad\textbf{$U$}\,(\%): utilizaci\'{o}n media del dispositivo GPU.",
        "legend_spd":   r"\quad\textbf{Spd}\,$=T_{\text{seq}}/T_{\text{exec}}$.",
        "legend_n_hpo": r"\textbf{$N$}: n\'{u}mero de trials HPO.",
        # Series notes (HPO legend)
        "series_mps":
            r"\quad\textbf{MPS}: procesos paralelos con servicio CUDA MPS activo, scheduler na\"{i}ve.",
        "series_fifo":
            r"\quad\textbf{FIFO}: Ray \emph{First In First Out}.",
        "series_asha":
            r"\quad\textbf{ASHA}: \emph{Asynchronous Successive Halving}.",
        "series_median":
            r"\quad\textbf{Median}: parada por mediana de curvas.",
        "series_hyperband":
            r"\quad\textbf{HB}: Hyperband.",
    },
    "en": {
        "babel_lang":      "english",
        # Size group labels — base table
        "size_small_base": r"Small models  (MLP / SimpleCNN / MobileNetV3-S,  $<100$\,MB/\emph{job})",
        "size_medium_base":r"Medium models  (ResNet-18,  $\approx\!230$\,MB/\emph{job})",
        "size_large_base": r"Large models   (ResNet-50,  $\approx\!450$\,MB/\emph{job})",
        # Size group labels — HPO table
        "size_small_hpo":  r"Small models  (SimpleCNN / MobileNetV3-S,  $<100$\,MB/\emph{job})",
        "size_medium_hpo": r"Medium models  (ResNet-18,  $\approx\!230$\,MB/\emph{job})",
        "size_large_hpo":  r"Large models   (ResNet-50,  $\approx\!450$\,MB/\emph{job})",
        # Column headers
        "col_exp":     "Exp.",
        "col_model":   "Model",
        "col_dataset": "Dataset",
        "col_type":    "Type",
        "col_n":       "$N$",
        # Compile labels
        "compile_yes": "with model compilation",
        "compile_no":  "without model compilation",
        # Caption templates
        "caption_base":
            r"Comparison of {exec_names} against the sequential baseline"
            r" in ensemble and cross-validation (CV) experiments, {cmp_lbl}.",
        "caption_hpo":
            r"Comparison of {exec_names} against the sequential baseline"
            r" in HPO experiments, {cmp_lbl}.{ray_note}",
        "caption_ray_note":
            "\n  Ray results are broken down by \\emph{trial scheduler}.",
        # Legend lines
        "legend_n":     r"\textbf{$N$}: number of \emph{jobs} in the group.",
        "legend_t":     r"\quad\textbf{$T$}\,(s): total wall-clock time.",
        "legend_u":     r"\quad\textbf{$U$}\,(\%): mean GPU utilization.",
        "legend_spd":   r"\quad\textbf{Spd}\,$=T_{\text{seq}}/T_{\text{exec}}$.",
        "legend_n_hpo": r"\textbf{$N$}: number of HPO trials.",
        # Series notes (HPO legend)
        "series_mps":
            r"\quad\textbf{MPS}: parallel processes with CUDA MPS service active, na\"{i}ve scheduler.",
        "series_fifo":
            r"\quad\textbf{FIFO}: Ray \emph{First In First Out}.",
        "series_asha":
            r"\quad\textbf{ASHA}: \emph{Asynchronous Successive Halving}.",
        "series_median":
            r"\quad\textbf{Median}: median stopping.",
        "series_hyperband":
            r"\quad\textbf{HB}: Hyperband.",
    },
}


def tt(key: str) -> str:
    """Return a LaTeX table string for the current language."""
    return _TABLE[_LANG][key]


# ── Plot strings (matplotlib) ─────────────────────────────────────────────────

_PLOT: dict[str, dict[str, str]] = {
    "es": {
        # Size / legend
        "size_small":             "Modelos pequeños  (<100 MB/job)",
        "size_medium":            "Modelos medianos  (~230 MB/job)",
        "size_large":             "Modelos grandes   (~450 MB/job)",
        "size_legend_header":     "Tamaño de modelo (VRAM/job)",
        "executor_legend_header": "Executor",
        # Shared axis
        "xlabel_experiment":      "Experimento",
        # Wall-clock
        "wallclock_ylabel":       "Tiempo de ejecución (s)",
        "wallclock_title":        "Tiempo Total de Ejecución por Executor",
        # Throughput
        "throughput_ylabel":      "Rendimiento (muestras/s)",
        "throughput_title":       "Rendimiento del Grupo por Executor",
        # Energy
        "energy_ylabel":          "Energía (J)",
        "energy_title":           "Consumo Energético por Executor",
        # Energy efficiency
        "energy_eff_ylabel":      "Eficiencia energética (muestras/J)",
        "energy_eff_title":       "Eficiencia Energética por Executor",
        # Speedup
        "speedup_ylabel":         "Speedup (vs. Secuencial)",
        "speedup_title":          "Speedup Relativo al Baseline Secuencial",
        "speedup_baseline_label": "Baseline (seq=1)",
        # GPU utilization
        "gpu_util_ylabel":        "Utilización GPU (%)",
        "gpu_util_title":         (
            "Utilización Media de GPU por Executor\n"
            "(seq: promedio por job ponderado en tiempo; mp/ray: monitor del dispositivo)"
        ),
        # VRAM
        "vram_ylabel":            "VRAM pico (MB)",
        "vram_title":             (
            "VRAM Pico por Executor\n"
            "(seq: máx por job; mp/ray: pico global del dispositivo durante el grupo)"
        ),
        # Scatter
        "scatter_xlabel":         "Utilización Media de GPU (%)",
        "scatter_ylabel":         "Tiempo de Ejecución (s)",
        "scatter_title":          (
            "Utilización de GPU vs. Tiempo de Ejecución\n"
            "Ideal: abajo-derecha  (alta util. GPU + bajo tiempo total)"
        ),
        "scatter_ideal":          "Zona ideal \u2193\u2192",
    },
    "en": {
        # Size / legend
        "size_small":             "Small models  (<100 MB/job)",
        "size_medium":            "Medium models  (~230 MB/job)",
        "size_large":             "Large models   (~450 MB/job)",
        "size_legend_header":     "Model size (VRAM/job)",
        "executor_legend_header": "Executor",
        # Shared axis
        "xlabel_experiment":      "Experiment",
        # Wall-clock
        "wallclock_ylabel":       "Wall-clock time (s)",
        "wallclock_title":        "Total Wall-Clock Time by Executor",
        # Throughput
        "throughput_ylabel":      "Throughput (samples/s)",
        "throughput_title":       "Group Throughput by Executor",
        # Energy
        "energy_ylabel":          "Energy (J)",
        "energy_title":           "Energy Consumption by Executor",
        # Energy efficiency
        "energy_eff_ylabel":      "Energy Efficiency (samples/J)",
        "energy_eff_title":       "Energy Efficiency by Executor",
        # Speedup
        "speedup_ylabel":         "Speedup (vs Sequential)",
        "speedup_title":          "Speedup Relative to Sequential Baseline",
        "speedup_baseline_label": "Baseline (seq=1)",
        # GPU utilization
        "gpu_util_ylabel":        "GPU Utilization (%)",
        "gpu_util_title":         (
            "Mean GPU Utilization by Executor\n"
            "(seq: time-weighted avg of per-job monitoring; mp/ray: device-level group monitor)"
        ),
        # VRAM
        "vram_ylabel":            "Peak VRAM (MB)",
        "vram_title":             (
            "Peak VRAM by Executor\n"
            "(seq: per-job max; mp/ray: device-wide peak across all parallel jobs)"
        ),
        # Scatter
        "scatter_xlabel":         "Mean GPU Utilization (%)",
        "scatter_ylabel":         "Wall-clock Time (s)",
        "scatter_title":          (
            "GPU Utilization vs. Wall-clock Time\n"
            "Ideal: bottom-right  (high GPU util + low total time)"
        ),
        "scatter_ideal":          "Ideal zone \u2193\u2192",
    },
}


def pt(key: str) -> str:
    """Return a matplotlib plot string for the current language."""
    return _PLOT[_LANG][key]
