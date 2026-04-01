# Plan: Resultados actualizados (seq vs MPS vs Ray)

**Status: DONE**
**Completado:** 2026-03-28

---

## Objetivo

Preparar visualizaciones y tabla comparativa seq vs MPS vs Ray con los 15 experimentos.

## Tareas completadas

1. **Plots actualizados con los 3 ejecutores**
   - `python -m plots.plotter` — soporta `seq mp ray`
   - 7 plots: wallclock, energy, speedup, gpu_util, vram_peak, energy_efficiency, scatter
   - Archivo: `plots/plotter.py`

2. **Tabla comparativa LaTeX** (`docs/tex/tabla_seq_vs_mps_vs_ray.tex`)
   - Columnas: Util. GPU, Wall-clock, Speedup para los 3 ejecutores

## Datos de referencia

- 15 experimentos × 3 ejecutores = 45 filas en `runs/master_groups.csv`
- Ray timestamps: 2026-03-18 (mismo día que MPS re-runs)
- Ejemplo E01: seq=237s, mp=154s (1.54x), ray=161s (1.47x)
- Ejemplo E11: seq=1973s, mp=986s (2.00x), ray=1291s (1.53x)
