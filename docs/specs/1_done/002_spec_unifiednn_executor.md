# Spec — Executor `unifiednn` (enfoque framework-level)

## Contexto y motivación

La propuesta de tesis (sección 4.2 y objetivo 5) define tres niveles de la pila a comparar:

- **Driver** — CUDA MPS (`MPSExecutor`)
- **Runtime** — Ray (`RayExecutor`)
- **Framework** — enfoque "inspirado en UnifiedNN"

Los dos primeros ya están implementados en `experiments/executors.py`. El tercero existe como placeholder que lanza `NotImplementedError` (`experiments/executors.py:709-729`). Hasta cerrar el placeholder, no se puede completar la comparación cross-stack que justifica la tesis.

El paper de referencia (Taki, Padmanabhan & Mastorakis, *UnifiedNN: Efficient Neural Network Training on the Cloud*, arXiv:2408.01331) propone un único proceso PyTorch con un único contexto CUDA que entrena varios modelos heterogéneos compartiendo operadores y memoria intermedia. Los directores de tesis aportan además una POC propia (`docs/Caso_de_estudio_para_probar_el_entrenamiento_de_múltiples_ANN_en_la_misma_GPU_en_paralelo_(MultiModel).ipynb`) con un wrapper más estricto (`MultiModel(nn.ModuleList)` + `MultiLoss`) que requiere mismo input/output entre las redes.

Las dos versiones son técnicamente distintas. Este spec las combina en dos fases dentro del mismo executor, eligiendo el path internamente según el tipo de workload.

**Outcome esperado**: `python -m experiments.cli --exp <ExX> --exec unifiednn` funciona para todos los E01–E15 ya soportados por `seq`/`mp`/`ray`, con métricas (T_group, throughput_group, energy_group, gpu_util_*, vram_peak_mb) comparables 1:1 a las de los otros executors y artifacts persistidos en el mismo formato.

## Arquitectura: tres caminos, un executor

| Camino | Workloads cubiertos | Approach técnico | Justificación |
|--------|---------------------|------------------|---------------|
| **Ensemble** | `ensemble` (E01–E06) | **MultiModel-style** (POC directores): wrapper que ejecuta forward de N sub-modelos con el **mismo batch X**, loss = sum(losses), un solo optimizer | Los miembros del ensemble comparten dataset, modelo, hiperparámetros y `SplitSpec(kind="fixed")`. Es el caso ideal del POC y permite validación 1:1 contra los números del notebook |
| **Homogeneous (fast)** | `cv` (E07–E11), `hpo` parcial (E12–E15) | **Forward fusionado con dataloaders/optimizers individuales**: 1 batch de cada sub-modelo se stackea en `(K, B, …)`, un único forward por el `MultiModel`, loss agregada como suma para un solo backward, K `optimizer.step()` distintos | CV siempre cumple la condición homogénea (mismos `model`+`batch_size`+`task`+`amp`). HPO también la cumple si el search-space no varía `batch_size`. Mantiene la unificación de kernels que es el aporte central de UnifiedNN |
| **Per-model (fallback)** | `hpo` con `batch_size` variable | Round-robin batch-by-batch: cada sub-modelo avanza un batch por turno con su loader/optimizer/loss propios | Único caso donde el forward fusionado no aplica (batches con shapes distintos). Igualmente preserva el contexto CUDA único |

`UnifiedNNExecutor.execute()` decide el camino mirando primero el tipo del experimento (`ensemble` vs `cv|hpo`) y, dentro de `cv|hpo`, llamando a `can_unify_homogeneous(jobs)` para distinguir el fast path del fallback. La función chequea que todos los jobs compartan `dataset`, `model`, `batch_size`, `task`, `amp` y `optimizer`. Lo que sí puede variar entre sub-modelos: `split` (CV), `lr` y `optimizer_kwargs` (HPO) — exactamente lo que estos workloads necesitan.

## Fase 1 — MultiModel para Ensemble

### Archivos

- **Crear** `experiments/unifiednn.py` con la lógica reutilizable del wrapper:
  - `class MultiModel(nn.Module)` — contiene `nn.ModuleList` con N sub-modelos. `forward(x)` retorna tensor `(n_models, batch_size, n_outputs)`. Mismo patrón que la POC.
  - `class MultiLoss(nn.Module)` — dado `yp` `(n_models, batch_size, n_classes)` y `y` `(batch_size,)`, calcula `loss_by_model[i] = CE(yp[i], y)` y `LOSS = loss_by_model.sum()`. Para `task=="regression"`, intercambiar por `MSELoss` y squeeze al estilo `TrainingManager._run_one_epoch:150-159`.
  - `class UnifiedTrainerEnsemble` — lógica del loop (instanciar K sub-modelos vía `Registries.get_model`; un dataloader vía `TrainingManager.make_dataloaders`; un optimizer construido con `_make_optimizer_scaler_crit` adaptado para los parámetros del wrapper; loop de epochs; evaluación final por sub-modelo).
  - `evaluate_per_model(multimodel, loader, device, task)` — corre el wrapper y calcula loss/acc desglosado por sub-modelo. Reusa el patrón de `TrainingManager._evaluate:44-102` indexando `yp[i]`.

- **Modificar** `experiments/executors.py::UnifiedNNExecutor`:
  - Reemplazar el cuerpo de `execute()` con un dispatcher por `type` del experimento.
  - Si `"ensemble"` → llama a `_execute_ensemble(jobs, gpu_index, seed)` interno.
  - Si `"cv"` o `"hpo"` → llama a `_execute_per_model(...)` interno (Fase 2).
  - `_execute_ensemble` instancia `UnifiedTrainerEnsemble`, monta `GPUMonitor` (group-level), corre el loop, recolecta resultados desglosados por sub-modelo y arma un `result` por cada job (mismo schema que retorna `TrainingManager.train_one`).
  - `group_metrics` se construye con `ExecutionStrategy._build_group_metrics(group_id, "unifiednn", ...)` para mantener compatibilidad con `ArtifactManager`.

### Loop de Fase 1 (alto nivel)

```python
sub_models = [Registries.get_model(job.model, n_classes, in_shape, dataset)
              for job in jobs]                    # K sub-modelos con seeds distintos
multi      = MultiModel(sub_models).to(device)
optimizer  = AdamW/SGD/Adam(multi.parameters(), ...)   # según jobs[0].optimizer
crit       = MultiLoss(K, n_classes, task=jobs[0].task)
scaler     = GradScaler("cuda") if jobs[0].amp else None
loader     = DataLoader(train_ds, batch_size=jobs[0].batch_size, ...)

for epoch in range(jobs[0].epochs):
    multi.train()
    for x, y in loader:
        opt.zero_grad(set_to_none=True)
        with autocast(...):
            yp = multi(x)                          # (K, B, n_classes)
            loss, loss_by_model = crit(yp, y)
        # backward unificado
        loss.backward()                            # o scaler.scale(loss).backward()+step
        optimizer.step()                           # o scaler.step / update

# Evaluación final desglosada
for i, job in enumerate(jobs):
    train_m_i = evaluate_one(multi.models[i], train_loader, device, job.task)
    val_m_i   = evaluate_one(multi.models[i], val_loader, device, job.task)
    results.append(_make_result_dict(job, train_m_i, val_m_i, ...))
```

**Detalle clave**: las semillas distintas (`seed + i`) se aplican antes de instanciar cada sub-modelo para obtener pesos iniciales distintos — equivalente al ensemble baseline.

## Fase 2 — Paper UnifiedNN para CV/HPO

### Archivos

- **Extender** `experiments/unifiednn.py`:
  - `class UnifiedTrainerPerModel` — mantiene listas paralelas `[model_i, loader_train_i, loader_val_i, opt_i, scaler_i, crit_i]`. Loop principal con **round-robin batch-by-batch**: para cada step global, avanza el iterador del sub-modelo `i = step % K`, ejecuta forward+backward+step solo para ese sub-modelo. Cuando un sub-modelo agota su iterador del epoch, se reinstancia para el siguiente epoch. Termina cuando todos los sub-modelos completaron `job.epochs` epochs.
  - El round-robin produce el solapamiento de kernels CUDA (fuente del speedup del approach UnifiedNN), sin requerir modelos homogéneos.

- **Modificar** `experiments/executors.py::UnifiedNNExecutor`:
  - `_execute_per_model(jobs, gpu_index, seed)`:
    - Para CV: cada job tiene un `SplitSpec(kind="kfold", split_id=i, ...)`. Aplicar `Splitter.make_split(train_ds, job.split)` por sub-modelo.
    - Para HPO: cada job tiene `lr` y `batch_size` propios. Construir un dataloader y un optimizer por sub-modelo.
    - Cargar el dataset una sola vez a memoria (compartido entre sub-modelos vía `Subset`).
    - Lanzar `UnifiedTrainerPerModel`.
    - Recolectar resultados individuales como en Fase 1.

## Restricciones de capacidad y batching

K sub-modelos viven **simultáneamente** en VRAM dentro del único proceso. Si la capacidad no alcanza, se **batchean los jobs en sub-grupos** que sí caben, ejecutados secuencialmente dentro del mismo executor (mismo patrón que `MPSExecutor` con su pooling cuando `eff_parallel < K`).

### Estimador de tamaño de sub-grupo

```python
profile     = Registries.PROFILES[f"{model}__{dataset}"]
free_vram   = get_free_vram_mb(gpu_index) * 0.95     # safety factor
K_eff_vram  = floor(free_vram / profile["vram_mb"])
K_eff       = min(K_eff_vram, K_total)               # tamaño de cada sub-grupo
```

Reusar `helpers.hardware.get_free_vram_mb` y `Registries.PROFILES[...]`. Si en la práctica la VRAM nunca es la binding constraint para los E01–E15 actuales (T4 15GB ≫ K · vram_per_model), el batching queda como **safety net** que no se activa, pero el código lo contempla para no romper en experimentos futuros más grandes.

### Loop de batching

```python
sub_groups = chunk(jobs, K_eff)                       # [[j1..jK_eff], [jK_eff+1..j2K_eff], ...]
results: list[dict] = []
T_group_total = 0
for sg in sub_groups:
    sg_results, sg_T = self._run_one_subgroup(sg, gpu_index, seed_offset)
    results.extend(sg_results)
    T_group_total += sg_T                             # tiempos secuenciales
group_metrics = self._build_group_metrics(...)
```

- Si `K_eff == K_total`: un único sub-grupo, comportamiento del proceso único puro.
- Si `K_eff < K_total`: se reportan resultados completos y `group_metrics` registra `K_eff` (efectivo) y `K = K_total`.
- Logueo: `[INFO] Pooling {K_total} jobs with K_eff={K_eff} unifiednn-subgroups` — análogo al log de MPS.

### RAM y CPU

- Modelo de un solo proceso es trivial; no hay overhead inter-proceso.
- CPU/DataLoader workers: `os.cpu_count() or 0` directo.
- La RAM por proceso se mide post-hoc para reportarla en las comparaciones cross-stack (UnifiedNN debería usar **menos RAM total** que MPS porque no hay duplicación de contexto), no para limitar la concurrencia.

## Métricas e instrumentación

- `GPUMonitor` a nivel **grupo** (un solo monitor para todo el run, ya que es un solo proceso). Mismo patrón que `MPSExecutor.execute:272-274`.
- Resultados individuales por sub-modelo: schema idéntico al de `TrainingManager.train_one:360-389` para que `ArtifactManager.save_run` y `append_individual` funcionen sin tocar.
- Group metrics vía `ExecutionStrategy._build_group_metrics(executor="unifiednn", ...)`. `total_samples` se calcula como suma de `train_size_i * job.epochs` por sub-modelo (igual que los otros executors).
- Energy y vram_peak: `gpu_group.energy_j` y `gpu_group.vram_peak_mb` salen directos de `GPUMonitor.summary()`.

## Verificación

1. **Smoke test post-rebase**: `python -m experiments.cli --list` debe listar E01..E15 sin error.
2. **Fase 1 — Ensemble**:
   - `python -m experiments.cli --exp E01 --exec unifiednn --gpu 0 --seed 42`
   - Esperado: `runs/E01/{timestamp}/` con 3 sub-directorios (committee_size=3), un `summary.json` por sub-modelo, master CSVs actualizados, `group.json` con `executor="unifiednn"`, `T_group` razonable comparado contra `--exec seq` y `--exec mp`.
   - Comparar accuracy de cada sub-modelo contra `--exec seq` con la misma seed: dentro de un rango razonable (las pérdidas y gradientes acumulados de varios sub-modelos pueden cambiar la dinámica de optimización levemente).
3. **Fase 2 — CV**:
   - `python -m experiments.cli --exp E07 --exec unifiednn --gpu 0 --seed 42`
   - Esperado: 3 folds entrenados en un solo proceso, accuracy por fold dentro de variación esperable vs `--exec seq`.
4. **Fase 2 — HPO**:
   - `python -m experiments.cli --exp E12 --exec unifiednn --gpu 0 --seed 42`
   - Esperado: 6 trials con LRs y batch sizes distintos, todos en un solo proceso. Cada uno con `total_time_s` propio y `final_val_loss`/`final_val_acc` reportados.
5. **Validación cross-executor**:
   - Para E01 y E07, comparar (a) `T_group` vs `seq` y `mp`, (b) `vram_peak_mb` (esperado: menor que `mp` por no duplicar contexto), (c) `energy_group` (esperado: comparable o menor a `mp`).
   - Estos números son la base de la sección de resultados del thesis para el nivel framework.

## Archivos críticos

- **Crear**: `experiments/unifiednn.py` — `MultiModel`, `MultiLoss`, `UnifiedTrainerEnsemble`, `UnifiedTrainerHomogeneous`, `UnifiedTrainerPerModel`, `evaluate_per_model`, `_build_job_result`, `can_unify_homogeneous`.
- **Modificar**: `experiments/executors.py` — cuerpo de `UnifiedNNExecutor` y método privado `_execute_subgrouped` que parametriza el trainer según el camino elegido en el dispatcher.
- **Reusar sin tocar**: `helpers/training.py` (TrainingManager static utils, JobSpec), `helpers/registries.py` (Registries.get_model, get_dataset, PROFILES), `helpers/splitting.py` (Splitter), `helpers/hardware.py` (GPUMonitor, get_free_vram_mb, optimize_cluster_layout), `helpers/artifacts.py` (ArtifactManager).
- **Tocar mínimamente**:
  - `helpers/hardware.py` — `optimize_cluster_layout` recibe el mismo contrato; solo se ajustó la nomenclatura del log impreso (`parallel=...` en vez de `jobs=...`) para no confundir cuando la cuenta representa "sub-modelos en un proceso" en vez de "procesos paralelos". El docstring documenta la dualidad.
  - `experiments/cli.py` — el dispatcher ya enchufa `unifiednn`, no requiere cambios.
  - `CHANGELOG.md` — entry por cada paso de diseño relevante.

## Optimizaciones aplicadas (en lenguaje natural)

Durante la validación empírica del executor surgieron varios cuellos de botella que motivaron extender el diseño original. Esta sección los describe en orden cronológico para dejar trazabilidad.

### 1. Estimación de concurrencia compartida con MPS/Ray

La primera versión del executor usaba un estimador propio (`vram_subgroup_size`) que solo consideraba VRAM y arrancaba con `num_workers=0` "para preservar la propiedad de un solo proceso". Esa decisión confundía dos cosas distintas: lo que UnifiedNN protege es **un único contexto CUDA**, no la ausencia de procesos hijos en CPU. Los workers del DataLoader son procesos auxiliares que solo hacen I/O y augmentations en CPU, así que no rompen el modelo "single-process" en el sentido relevante. Sin prefetch, en CV cada step bloqueaba esperando las augmentations de CIFAR-10 y el wall-clock se inflaba 2.7× respecto de MPS.

La corrección fue reusar `optimize_cluster_layout` (el estimador conjunto de jobs+workers que ya usaban MPS y Ray) con dos llamadas distintas según el camino:
- **Ensemble / Homogeneous (un proceso real con K sub-modelos)**: se le pasa `vram_mb = profile.vram_mb · K`, `max_jobs=1`, así el estimador entiende que hay un único proceso disputando CPU+RAM y devuelve el número óptimo de workers totales.
- **Per-model (round-robin con K loaders)**: se le pasa `vram_mb = profile.vram_mb`, `max_jobs=K`, exactamente como lo hace MPS. El número de workers que devuelve representa "workers por job"; el trainer divide ese presupuesto entre los K loaders del proceso (`workers_per_loader = num_workers // K`) para evitar oversubscription cuando los K loaders viven juntos.

### 2. Forward fusionado con dataloaders individuales (camino "Homogeneous")

El round-robin batch-by-batch del per-model trainer original tenía un overhead de Python intrínseco: cada step dispatchaba un forward por sub-modelo, uno detrás del otro. La consecuencia era que el wall-clock de CV (E07) bajaba a ~13% por debajo de `seq`, pero seguía 33% por encima de MPS porque MPS sí paraleliza realmente a nivel de proceso.

La observación que motiva el camino Homogeneous: en CV todos los folds usan **idéntica arquitectura e idéntico batch_size** (solo cambia el split). En HPO con search-space que no varía `batch_size`, lo mismo. Bajo esa condición, podemos hacer una sola pasada `multi.forward_per_sub(stack_de_K_batches)` que devuelve `(K, B, n_classes)`. Cada sub-modelo recibe su propio batch (uno de su DataLoader, con el split que le toca o el `lr` que le toca probar), pero el forward se ejecuta como una unidad. La pérdida se calcula por sub-modelo y se agrega como suma para que un solo `backward` propague gradientes correctos a cada sub-árbol de parámetros (los sub-modelos son disjuntos, así que el gradiente de la suma se descompone naturalmente). Después se aplican los K `optimizer.step()` separados con sus respectivos `lr`.

### 2.b Bucketing parcial por compatibilidad (mezcla de caminos)

La detección "todo o nada" del primer diseño limitaba el camino fast a casos donde **todos** los jobs eran estructuralmente idénticos. Esto descartaba HPO con `batch_size` variable: aunque hubiera sub-grupos internos compatibles entre sí (todos los trials con `batch_size=64`, por ejemplo), el detector retornaba False y el experimento entero caía al per-model fallback.

`group_by_homogeneity(jobs)` reemplaza al detector booleano: parte la lista de jobs en buckets donde cada bucket comparte la signatura `(dataset, model, batch_size, task, amp, optimizer)`. El dispatcher arma un plan de ejecución mixto:

- Buckets **fusables** (tamaño ≥ 2) → `UnifiedTrainerHomogeneous`, en una **sola** llamada que los recibe todos juntos. Cuando hay más de un bucket fusable, el trainer los **entrelaza batch-by-batch en su outer loop**: cada paso global procesa un batch de cada bucket activo, despachándolos por sus respectivos streams CUDA. Este detalle es importante porque la versión inicial los corría secuencialmente (un bucket termina, después arranca el siguiente) — lo que en HPO con dos buckets equivalía a correr dos veces seguidas el caso CV: E12 daba 281 s, ~2× MPS, esencialmente seq. Con los buckets entrelazados, los kernels de un bucket cubren los huecos del otro y el wall-clock se acerca al de un único bucket grande.
- Buckets de **tamaño 1** (loners) → se juntan TODOS en una sola pasada de `UnifiedTrainerPerModel` (round-robin), con `optimize_cluster_layout` calculado para `K_loners` jobs paralelos. Wrapping un único sub-modelo en `MultiModel` agregaría el overhead de los streams sin ningún paralelismo de kernels que aprovechar.
- Si NO hay buckets ≥ 2 → todo va al per-model (caso degenerate de máxima heterogeneidad).
- Si NO hay loners → todo va por Homogeneous, uno o varios buckets entrelazados.

El plan se loguea al inicio del run, p. ej.:

```
[unifiednn] homogeneous: 6 jobs → 2 buckets [3, 3] (interleaved fused forwards)
[unifiednn] mixed plan: 6 jobs → homogeneous buckets [3, 2] (interleaved) + 1 loner(s) in a per-model round-robin
```

**Estimación única para fusables.** Cuando hay buckets fusables, todos sus sub-modelos viven simultáneamente en VRAM dentro de un solo proceso, así que el estimador se llama una sola vez con `vram_mb = profile.vram_mb · K_fusable_total, max_jobs=1` y devuelve el `workers` para ese proceso. El trainer reparte ese presupuesto entre los `K_fusable_total` loaders activos. Esto reemplaza la estimación-por-bucket de la primera versión, que tenía sentido cuando los buckets eran secuenciales pero no cuando están vivos al mismo tiempo.

**Validación de VRAM antes del entrelazado.** El entrelazado solo aplica si los `K_fusable_total` sub-modelos efectivamente caben juntos en VRAM. El dispatcher pregunta `_vram_fits(profile.vram_mb · K_fusable_total, gpu_index, safety=0.95)`: si la GPU tiene espacio (con un margen del 5 %), se construye una sola entrada del plan con todos los fusables y el trainer los entrelaza. Si no entran, el dispatcher cae a **buckets secuenciales** — una entrada del plan por bucket, ejecutados uno a la vez por el mismo `UnifiedTrainerHomogeneous`. Esa fallback siempre funciona porque cada bucket es, por construcción, la unidad mínima de homogeneidad y por lo tanto cabe individualmente (si no, el experimento no podría correr en ese hardware con ningún executor). El log explica la decisión: el caso fallback imprime `interleaved fusables would need {N} MB of VRAM — falling back to sequential buckets`.

**Reproducibilidad de seeds.** El bucketing reordena los jobs internamente, así que la simple aritmética `seed + i` (con `i` siendo la posición secuencial) produciría seeds distintos a los que `seq`/`mp`/`ray` asignan al mismo job. Para preservar la comparabilidad cross-executor el dispatcher mapea cada job a su **índice original en `all_jobs`** y le asigna `seed + original_index`. Cada trainer recibe ya una lista `seeds: list[int]` paralela a `jobs`, y se aplica `Utils.set_seed(seeds[i])` para cada sub-modelo. Resultado: aunque dos jobs caigan en el bucket 1 y otro en el bucket 2, los tres tienen exactamente los seeds que tendrían si corrieran como procesos separados de MPS.

### 3. CUDA streams por sub-modelo en el `MultiModel`

Aún con un solo forward conjunto, los kernels CUDA de los K sub-modelos por defecto van al stream default y se ejecutan en serie. Para permitir que el scheduler de la GPU los entrelace, `MultiModel` crea de forma perezosa un `torch.cuda.Stream` por sub-modelo la primera vez que toca CUDA. Cada `m(x)` (o `m(xs[i])` en el camino Homogeneous) se lanza con `torch.cuda.stream(streams[i])` antes de un `torch.cuda.synchronize` final para que el `torch.stack` reciba todos los outputs ya materializados. Esto da paralelismo a nivel kernel sin tocar la lógica de autograd ni el GradScaler, y aplica a los tres caminos (Ensemble, Homogeneous y Per-model) automáticamente.

El beneficio es modesto y depende del tamaño de los kernels: en redes con muchos kernels chicos (MobileNetV3, SimpleCNN) el solapamiento mejora más que en redes con kernels grandes que ya saturan la GPU por sí solos (ResNet50). En el camino Per-model los streams están presentes pero el round-robin Python serializa los launches batch-por-batch, así que la ganancia es menor; el camino Homogeneous es el que aprovecha streams al máximo porque los K launches del forward conjunto son ininterrumpidos.

### 4. Caché de compilación con `torch.compile`

`torch.compile` cachea grafos por (arquitectura, dtype, shape). En el camino Homogeneous los K sub-modelos son idénticos a nivel arquitectura, así que la primera compilación llena el cache y las K-1 restantes son hits. Esto sale gratis cuando el experimento se corre con `--compile`; no requiere cambios en nuestro código.

## Recomendación operativa

- Para CV (E07–E11): el camino Homogeneous siempre aplica.
- Para HPO (E12–E15): aplica cuando el search space no varía `batch_size`. Si lo varía, el camino Per-model con round-robin es el fallback; sigue corriendo en un solo proceso/contexto CUDA, ahorrando el overhead de duplicación que MPS paga, pero sin la ganancia de Python por el forward fusionado.
- Para Ensemble (E01–E06): no cambió — sigue siendo el caso más sencillo y rápido del executor.
