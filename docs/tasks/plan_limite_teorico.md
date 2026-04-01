# Plan: Análisis de límite teórico de hardware

**Status: IN PROGRESS**
**Branch:** `feat/theoretical-limit`

---

## Objetivo

Diseñar e implementar un análisis del "techo" de throughput de la T4 bajo diferentes estrategias de paralelización. Responde: ¿cuál es el recurso que limita la concurrencia para cada tamaño de modelo?

## Concepto

Curva de saturación: throughput agregado vs N jobs concurrentes, hasta el plateau. Comparado contra un límite analítico de 4 recursos.

---

## Parte A: Extender GPUMonitor con `mem_bw_util`

**Archivo:** `helpers/hardware.py` (~línea 351)

`nvmlDeviceGetUtilizationRates()` ya retorna `.memory` (memory bandwidth util %) pero se descarta. Cambios:
- Capturar `rates.memory` en `_run()`
- Agregar `mem_bw_util_pct` al dict de samples
- Agregar `mem_bw_util_mean` y `mem_bw_util_max` a `summary()`
- Actualizar fieldnames en `helpers/artifacts.py`

## Parte B: Modelo analítico (`compute_theoretical_limits()`)

**Archivo:** `helpers/hardware.py` (después de `optimize_cluster_layout()`)

```
N_max_vram    = floor(VRAM_libre × 0.95 / VRAM_por_job)
N_max_bw      = floor(100 / mem_bw_util_single_job%)
N_max_compute = floor(100 / SM_util_single_job%)
N_max_cpu     = estimate_max_parallel()

N_teórico = min(N_max_vram, N_max_bw, N_max_compute, N_max_cpu)
```

Retorna dict con todos los valores y `binding_resource`.

## Parte C: Script de barrido de saturación

**Archivo:** `scripts/run_saturation_sweep.py` (nuevo)

Para cada modelo representativo (MLP, MobileNetV3, ResNet18, ResNet50):
1. MPS start
2. N=1: baseline single-job (con GPUMonitor, obtiene SM util y mem BW util)
3. N=2..N_max: jobs concurrentes vía MPS, mide throughput agregado
4. Guarda en `runs/saturation_sweep.csv`
5. MPS stop

- 3 epochs por punto de sweep
- Reutiliza `train_one()`, `MPSManager`, patrón spawn+queue de `MPSExecutor`
- `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE = 100 // N` por worker
- Detecta OOM y plateau, cap en `--max-n 20`

CLI: `python scripts/run_saturation_sweep.py [--models ...] [--epochs 3] [--max-n 20]`

## Parte D: Visualizaciones

**Archivo:** `plots/saturation.py` (nuevo)

1. **Curva de saturación** — X=N, Y=throughput(samples/s), líneas verticales en N_teórico
2. **Breakdown de cuellos de botella** — barras horizontales mostrando qué recurso limita
3. **Eficiencia** — throughput_real / (throughput_single × N) vs N
4. **Utilización de recursos** — SM util y mem BW util vs N

CLI: `python -m plots.saturation [--sweep-csv runs/saturation_sweep.csv]`

---

## Papers de referencia

- Robroek et al. 2022 — "An Analysis of Collocation on GPUs for DL Training" (arXiv:2209.06018)
- Yang et al. 2020 — "Hierarchical Roofline for DL" (arXiv:2009.05257)
- Elvinger et al. 2025 — "GPU Resource Interference" (arXiv:2501.16909)
- HFTA (docs/papers/) — upper bound teórico con kernel fusion

---

## Archivos críticos

| Archivo | Acción |
|---------|--------|
| `helpers/hardware.py` | Editar: GPUMonitor + `compute_theoretical_limits()` |
| `helpers/artifacts.py` | Editar: fieldnames de gpu_samples |
| `scripts/run_saturation_sweep.py` | NUEVO |
| `plots/saturation.py` | NUEVO |
| `scripts/run_saturation.sh` | NUEVO (wrapper conveniente) |
| `CLAUDE.md` | Editar: agregar nuevos comandos/archivos |

## Orden de implementación

1. ✅ Parte A: `mem_bw_util` en GPUMonitor
2. ✅ Parte B: `compute_theoretical_limits()` en hardware.py
3. Parte C: script de sweep
4. Parte D: plots de saturación
5. Docs: CLAUDE.md + run_saturation.sh
