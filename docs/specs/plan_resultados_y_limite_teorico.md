# Plan: Resultados actualizados + Análisis de límite teórico

**Creado:** 2026-03-28

---

## Tarea 1: Comunicar resultados actualizados (MPS mejorado + Ray)

**Objetivo:** Preparar visualizaciones y tabla comparativa seq vs MPS vs Ray.

### Pasos

1. **Generar plots actualizados con los 3 ejecutores**
   - Correr `python -m plots.plotter` (ya soporta `seq mp ray`)
   - Los 7 plots existentes ya incluyen Ray: wallclock, energy, speedup, gpu_util, vram_peak, energy_efficiency, scatter
   - Archivo: `plots/plotter.py`

2. **Generar tabla comparativa LaTeX actualizada**
   - La tabla actual (`docs/tex/tabla_seq_vs_mps.tex`) solo muestra seq vs MPS
   - Crear nueva tabla `docs/tex/tabla_seq_vs_mps_vs_ray.tex` con columnas de Ray
   - Agregar: Util. GPU Ray, Wall-clock Ray, Speedup Ray

### Datos clave de los resultados actuales
- 15 experimentos × 3 ejecutores = 45 filas en master_groups.csv
- Ray timestamps: 2026-03-18 (mismo día que MPS re-runs)
- Ejemplo E01: seq=237s, mp=154s (1.54x), ray=161s (1.47x)
- Ejemplo E11: seq=1973s, mp=986s (2.00x), ray=1291s (1.53x)

---

## Tarea 2: Análisis del límite teórico de hardware

**Objetivo:** Diseñar e implementar un análisis del "techo" de throughput de la T4 bajo diferentes estrategias de paralelización.

### Concepto

¿Cuál es el límite de carga que soporta la máquina (CPU+RAM+VRAM)? → Se mapea a una **curva de saturación**: throughput agregado vs N jobs concurrentes, hasta el plateau.

### Parte A: Modelo analítico (4 techos)

Para cada modelo representativo (MLP, MobileNetV3, ResNet18, ResNet50), calcular:

```
N_max_vram    = floor(VRAM_libre × 0.95 / VRAM_por_job)
N_max_bw      = floor(100 / mem_bandwidth_util_single_job%)   ← requiere cambio en GPUMonitor
N_max_compute = floor(100 / SM_util_single_job%)
N_max_cpu     = ya calculado por estimate_max_parallel()

N_teórico = min(N_max_vram, N_max_bw, N_max_compute, N_max_cpu)
```

**Cambio necesario:** Agregar `memory_util` al `GPUMonitor` en `helpers/hardware.py` (~línea 346).
NVML ya retorna esto en `nvmlDeviceGetUtilizationRates().memory` — 1 línea de cambio.

### Parte B: Experimentos de saturación empírica

Script standalone `scripts/run_saturation_sweep.py` que para cada modelo representativo:
1. Ejecute N=1, 2, 3, ..., N_max jobs concurrentes idénticos vía MPS
2. Mida throughput agregado, SM util, mem BW util, VRAM, potencia
3. Genere curvas de saturación

### Visualizaciones propuestas

1. **Curva de saturación**: X = N jobs concurrentes, Y = throughput agregado (samples/s), una línea por tamaño de modelo. Líneas verticales en N_teórico.
2. **Breakdown de cuellos de botella**: qué recurso limita la concurrencia por modelo.
3. **Eficiencia**: throughput_real / throughput_teórico, MPS vs Ray.

### Papers de referencia

- Robroek et al. 2022 — "An Analysis of Collocation on GPUs for DL Training" (arXiv:2209.06018)
- Yang et al. 2020 — "Hierarchical Roofline for DL" (arXiv:2009.05257)
- Elvinger et al. 2025 — "GPU Resource Interference" (arXiv:2501.16909)
- HFTA (ya en docs/papers/) — upper bound teórico con kernel fusion

---

## Tarea 3: Experimentos small

Los experimentos **E05 y E06** (MLP en CaliforniaHousing, 20MB VRAM/job) muestran speedup marginal (~1.9x):
- GPU util secuencial: ~8% → no hay subutilización que recuperar
- Causa: jobs tan livianos (~5s) que el overhead de scheduling domina

### Opciones

1. Aumentar epochs (20 → 100+) → jobs más largos, overhead menos relevante
2. Cambiar a SimpleCNN o MobileNetV3
3. Cambiar a CIFAR-10 (más compute)
4. **Dejar como están** (recomendación actual) → sirven como caso de estudio de "cuándo NO paralellizar"

---

## Orden de ejecución

1. ✅ **Tarea 1**: Generar plots y tabla con Ray — **en progreso**
2. **Tarea 2.A**: Agregar `memory_util` al GPUMonitor
3. **Tarea 2.B**: Crear `scripts/run_saturation_sweep.py`
4. **Tarea 2**: Ejecutar sweep en GCP y generar visualizaciones
5. **Tarea 3**: Solo documentar interpretación (sin código)

## Archivos críticos

| Archivo | Acción |
|---------|--------|
| `plots/plotter.py` | Verificar que plots incluyen Ray |
| `docs/tex/tabla_seq_vs_mps.tex` | Referencia para crear la nueva tabla |
| `docs/tex/tabla_seq_vs_mps_vs_ray.tex` | NUEVO — tabla con los 3 ejecutores |
| `helpers/hardware.py` | Agregar `memory_util` al GPUMonitor (~línea 346) |
| `scripts/run_saturation_sweep.py` | NUEVO — script de barrido de saturación |
| `runs/master_groups.csv` | Fuente de datos para tabla y plots |
| `runs/master_individual.csv` | SM_util single-job para modelo analítico |
