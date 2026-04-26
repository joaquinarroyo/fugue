# Spec — Training Performance Tweaks

## Contexto y motivación

Una vez completado el primer sweep E01–E15 con `UnifiedNNExecutor`, el análisis cross-executor mostró que UnifiedNN **gana en VRAM siempre** (~36% promedio vs MPS) pero **pierde en T_group** en CV/HPO con sub-modelos chicos (~50% GPU util sostenido vs 90–98% de MPS/Ray). El bottleneck está identificado: en régimen single-process Python, el host no alimenta la GPU al ritmo necesario porque los kernels de ResNet18 con bs=64/128 son ms-cortos y entre ellos hay autograd graph build + optimizer dispatch + DataLoader pull en serie.

Este documento inventaria las optimizaciones de performance aplicables al sistema completo (seq/mp/ray/unifiednn) y al executor UnifiedNN específicamente, separando lo ya implementado de lo pendiente, con lecciones aprendidas para no re-cometer errores.

## Lección operativa fundacional

**No tocar helpers compartidos para optimizaciones específicas de un executor.** El PR #8 (commit `50357aa`, revertido por `54fe9f0`) aplicó `fused=True` directamente sobre `TrainingManager._make_optimizer_scaler_crit` y `drop_last=True` por defecto sobre `make_dataloaders`. Esto cambiaba el comportamiento de `seq`/`mp`/`ray` simultáneamente, invalidando los runs históricos para comparación. La corrección (commit `ca57bba`) introduce **kwargs opt-in en los helpers compartidos** y **funciones locales en el executor** que la consumen. Resultado: seq/MPS/Ray son byte-identical al pre-cambio; UnifiedNN obtiene la optimización vía paths separados.

**Regla**: cualquier mejora futura cuya semántica no sea estrictamente neutral (puede cambiar accuracy, throughput o VRAM en otros executors) **debe** introducirse como kwarg opt-in con default `=` comportamiento histórico.

## Optimizaciones aplicadas

### 1. `drop_last_train: bool = False` (opt-in) en `make_dataloaders`
- **Archivo**: `helpers/training.py:248`
- **Quién la usa**: UnifiedNN (`drop_last_train=True`); seq/MPS/Ray quedan con default `False`.
- **Beneficio para UnifiedNN**: train batches con shape estable → cuDNN cache de algorithms se mantiene caliente entre epochs; el path `homogeneous` puede asumir `min(x.size(0)) == bs` sin truncar; CUDA Graphs (al activar `mode="reduce-overhead"`) puede capturar grafo estable.
- **Costo**: se descartan 0–`bs-1` samples del último batch de cada epoch — bajo el ruido seed-to-seed.

### 2. `mode: str = "default"` (opt-in) en `maybe_compile`
- **Archivo**: `helpers/training.py` (en `maybe_compile`).
- **Quién la usa**: UnifiedNN pasa `mode="reduce-overhead"` para activar CUDA Graphs vía Inductor; seq/MPS/Ray usan el default.
- **Beneficio**: CUDA Graphs colapsa la secuencia de kernel launches en una captura replayeable, eliminando el overhead Python por step. En régimen host-bound (sub-modelos chicos) este es el lever principal.
- **Riesgo**: la combinación con `torch.cuda.stream(...)` switching dentro del forward emite kernels Inductor con índices fuera de rango (verificado empíricamente: device-side asserts `0 <= tmp4 < 9`). UnifiedNN gating `use_streams=False` cuando compile está activo evita este conflicto.

### 3. `MultiModel.use_streams` flag
- **Archivo**: `experiments/unifiednn.py:79`.
- **Beneficio**: en modo eager `use_streams=True` permite que la GPU entrelace kernels de sub-modelos independientes via `torch.cuda.Stream` por sub-modelo. En modo `reduce-overhead` se setea `use_streams=False` porque el backend `cudagraphs` rechaza user-created streams dentro del scope capturado (issues #114320, #155679, #170241 de PyTorch).
- **Resultado**: dos paths complementarios — eager con paralelismo de streams, compile con CUDA Graphs.

### 4. `_build_bucket_optimizer`: bucket-wide single optimizer
- **Archivo**: `experiments/unifiednn.py:300`.
- **Diseño**: un único `Adam`/`AdamW`/`SGD` por bucket con un `param_group` por sub-modelo, `fused=True` (Adam/AdamW) o `foreach=True` (SGD). Colapsa K llamadas Python `step()` a una sola que internamente itera con kernels fundidos.
- **Quién la usa**: UnifiedNN homogeneous path únicamente. Local al executor — no toca `_make_optimizer_scaler_crit`.
- **Beneficio**: para K=6 sub-modelos × ~80 param tensors × 3 ops/tensor por step en `optim.AdamW` clásico → ~1440 kernel launches. Con fused/foreach + bucket-wide, ~6 → reducción de dos órdenes de magnitud en dispatch.
- **Lección**: la versión naive (PR #8) aplicaba `fused=True` directamente al helper compartido; revertida porque cambiaba seq/MPS/Ray en silencio. El path local preserva la mejora donde duele sin contaminar.

### 5. `_vectorized_loss` con `epoch_mask`
- **Archivo**: `experiments/unifiednn.py`.
- **Diseño**: una sola `cross_entropy` sobre `(K·B, C)` reshape en lugar de K llamadas en list-comp. `epoch_mask` zero-masks la contribución de sub-modelos terminados → la K dispatched es estática step-a-step (graph-capture friendly).
- **Beneficio**: K kernel launches → 1; permite CUDA Graphs porque la forma del grafo no cambia cuando un fold/trial termina.

### 6. `_step_bucket` con K fijo + `param_group.lr=0` para freezing
- **Archivo**: `experiments/unifiednn.py`.
- **Diseño**: en lugar de `still_active`/`forward_per_sub_subset` que cambian dinámicamente la K dispatched, el step itera siempre sobre los K iniciales. Sub-modelos terminados se "congelan" via `epoch_mask=0` (no contribuyen al gradiente) y `lr=0` en su `param_group` (no se actualizan aunque tengan gradiente).
- **Beneficio**: estructura de step idéntica entre iteraciones → CUDA Graphs captura una sola vez y replayea.

### 7. Workers floor para K grande vs pocos CPUs
- **Archivo**: `experiments/unifiednn.py`.
- **Diseño**: `max(min(2, num_workers), num_workers // K)` — garantiza que un K grande relativo a `cpu_count()` no colapse `num_workers` a 0 (lo que forzaría DataLoader sincrónico bloqueando el enqueue loop hacia GPU).

## Optimizaciones pendientes

### A. `channels_last` memory format (alta prioridad para Conv-heavy)
- **Aplicable a**: ResNet18 (E01, E02, E08, E10, E12), ResNet50 (E03, E04, E11, E13), MobileNetV3 (E07, E09, E15), SimpleCNN (E14). **No aplicable**: MLP (E05, E06).
- **Diseño**: `model.to(memory_format=torch.channels_last)` después del `.to(device)`, y en cada batch `x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)`.
- **Beneficio esperado**: 1.2–1.5× en ResNet con AMP en T4 (Tensor Cores), según PyTorch docs. Marginal en SimpleCNN/MobileNetV3 chicos.
- **Costo de implementación**: PyTorch **no propaga memory_format del modelo a los inputs** automáticamente — hay que tocar todos los `.to(device)` de inputs en `_run_one_epoch`, `_evaluate`, `_step_bucket`, `evaluate_per_model`, `TrainActor.run`, `HpoTrainable.__call__`. ~6–8 archivos. Tests A/B contra runs actuales necesarios para confirmar speedup en T4 (no medido en este proyecto).
- **Riesgo**: BatchNorm con channels_last + AMP puede tener edge cases con shapes irregulares; validar que train/val accuracy no se mueve > 1pp.
- **Decisión sugerida**: aplicar como **opt-in con flag** (`use_channels_last: bool = False` en helpers + per-job según `in_shape == (C, H, W)`).

### B. `prefetch_factor` mayor en DataLoader
- **Aplicable a**: todos los executors.
- **Diseño**: subir `prefetch_factor` de default 2 a 4–8 en `make_dataloaders` para que cada worker mantenga más batches encolados.
- **Beneficio esperado**: <5% — el bottleneck no es I/O sino dispatch.
- **Costo**: trivial (1 línea).
- **Decisión sugerida**: agregar como parámetro con default conservador; aplicar A/B sobre E07 antes de subir.

### C. HFTA-style operator fusion (cambio mayor, fuera de scope inmediato)
- **Aplicable a**: UnifiedNN homogeneous path con sub-modelos arquitectónicamente idénticos.
- **Diseño**: reescribir cada arquitectura (ResNet18, ResNet50, MobileNetV3, SimpleCNN, MLP) reemplazando `nn.Conv2d`/`nn.Linear`/`nn.BatchNorm2d` por sus equivalentes HFTA (`Conv2d(in*K, out*K, groups=K)`, batched matmul, custom GroupBN). Esto fusiona los K modelos a nivel **operador**, no solo a nivel **wrapper** como hace nuestro `MultiModel`.
- **Beneficio esperado**: 2.4–11.5× speedup según paper HFTA (Wang et al., MLSys 2021), validado en Turing (T4-class).
- **Costo de implementación**: 3–5 días — el repo HFTA tiene `ResNet18` pre-implementado pero hay que adaptarlo; los otros modelos requieren reescritura completa.
- **Riesgo**: bugs sutiles en BN/init/skip connections; rompe la generalidad del approach (solo funciona con sub-modelos idénticos).
- **Decisión sugerida**: dejar como **future work** explícito en la tesis. Citar HFTA como contraste y mencionar que sería el siguiente paso natural si se quiere maximizar speedup en HPO/CV.

### D. `torch.set_float32_matmul_precision('high')`
- **Aplicable a**: todos los executors en CUDA con AMP off (FP32 puro).
- **Beneficio esperado**: marginal cuando AMP fp16 está activo (la mayoría de nuestros experimentos). Para FP32 puro, ~10% en convs vía TF32.
- **Costo**: 1 línea en setup global.
- **Decisión sugerida**: skip — todos nuestros runs benchmark usan AMP.

## Plan de validación

Cualquier optimización pendiente que se apruebe debe ser validada con un sweep A/B controlado:

1. **Branch dedicada** (`experimental/<nombre-tweak>`) sobre `main` actual.
2. **Re-correr la suite completa** seq+mp+ray+unifiednn × E01–E15 con la mejora activa, persistir como nuevas filas en `runs/master_groups.csv` (sin borrar las anteriores).
3. **Comparar pareado**: para cada (exp, executor) comparar T_group/throughput/energy/vram_peak entre versión con tweak y versión sin. Reportar mean delta y ver si supera la varianza inter-run típica (~5%).
4. **Decisión de merge**: aplicar en main si la mejora promedio en al menos un workload type (ensemble/cv/hpo) supera el ruido y no degrada otros.

## Optimizaciones descartadas explícitamente

| Optimización | Razón |
|---|---|
| Threading per-bucket en outer loop | Probado en commits intermedios — el GIL de Python serializa el dispatch host-side igualmente. T_group no mejora. |
| `torch.compile(mode="reduce-overhead")` con `cudagraph_mark_step_begin` | Probado — emite kernels Inductor con asserts device-side fatales (`0 <= tmp4 < 9`) por interacción con multi-stream + multi-bucket. La versión actual de UnifiedNN evita el conflicto vía `use_streams=False` cuando compile activo. |
| `torch.compile(mode="default")` | Probado — agrega overhead de compilación (~1–3 min warmup) sin ganancia mensurable en kernels ResNet18 + bs<256 en T4 (cuDNN ya está bien optimizado para ese tamaño). |
| `fused=True` en `_make_optimizer_scaler_crit` (helper compartido) | Probado en PR #8 — revertido porque modifica seq/MPS/Ray en silencio e invalida los runs históricos. La versión correcta es `_build_bucket_optimizer` local en UnifiedNN.

## Archivos relevantes

| Archivo | Optimizaciones aplicadas |
|---|---|
| `helpers/training.py` | `drop_last_train` kwarg opt-in en `make_dataloaders`; `mode` kwarg opt-in en `maybe_compile`. |
| `experiments/unifiednn.py` | `MultiModel.use_streams`; `_build_bucket_optimizer`; `_vectorized_loss`; `epoch_mask`; workers floor. |
| `experiments/executors.py` | sin tocar (UnifiedNNExecutor sigue dispatchando por `type` del experimento). |
