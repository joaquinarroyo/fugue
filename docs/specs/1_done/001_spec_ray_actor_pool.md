# Spec: Ray ActorPool precalentado para ensemble/CV

**Estado:** pending
**Archivo principal:** `experiments/executors.py`
**Motivación:** Ray pierde contra MPS en todos los experimentos (1.65× vs 1.88× promedio). La causa principal es que el path ensemble/CV actual (`_execute_tasks`) usa `ray.remote` cold tasks: cada invocación re-inicializa CUDA context, recarga el dataset y re-crea los DataLoader workers desde cero — K veces para K jobs. Con actores persistentes esto se hace una sola vez por actor.

---

## Contexto: flujo actual

```
_execute_tasks(jobs, ...)
  ├── ray.remote(_ray_task_worker).options(num_gpus=1/N, num_cpus=0.5)
  └── futures = [remote_fn.remote(jd, nw, N) for jd in job_dicts]
      └── ray.get(futures)          # recoge todos al final

_ray_task_worker(job_dict, num_workers, eff_parallel):
  ├── _ray_dict_to_job(job_dict)    # deserializa
  ├── set_per_process_memory_fraction(1/N)   # setup CUDA
  └── train_one(job, ...)           # carga dataset, crea loaders, model, etc.
```

**Overhead por task (ocurre K veces):**
| Item | Costo estimado |
|------|---------------|
| CUDA context init (1ª vez del proceso) | ~200–500 ms |
| `Registries.get_dataset()` | I/O variable |
| DataLoader worker fork (×`num_workers`) | ~50–200 ms |
| `set_per_process_memory_fraction` | trivial |

---

## Diseño propuesto

### Invariante clave

Todos los jobs de un grupo (`exp_id`) comparten el mismo `dataset`, `gpu_index`, `num_workers` y `eff_parallel`. Lo que varía por job: `seed`, `split`, `model` (pesos), `lr`, `batch_size`.

→ Todo lo que depende solo del grupo se inicializa en `__init__`. Todo lo que varía por job se hace en `run()`.

### `_TrainActor` (nuevo, nivel módulo)

```python
@ray.remote
class _TrainActor:
    def __init__(self, dataset_name: str, gpu_index: int,
                 num_workers: int, eff_parallel: int) -> None:
        # ── CUDA setup (una vez) ──────────────────────────────────────────
        self.device, self.device_type = Utils.get_device(gpu_index)
        if self.device.type == "cuda" and eff_parallel > 1:
            torch.cuda.set_per_process_memory_fraction(
                1.0 / eff_parallel, gpu_index
            )
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = True

        # ── Dataset (una vez) ────────────────────────────────────────────
        self.train_ds, _, self.n_classes, self.in_shape = (
            Registries.get_dataset(dataset_name)
        )

        # ── Parámetros reutilizados ──────────────────────────────────────
        self.num_workers = num_workers
        self.eff_parallel = eff_parallel
        self.gpu_index = gpu_index

    def run(self, job_dict: dict) -> dict:
        # ── Por job ───────────────────────────────────────────────────────
        job, seed, _ = _ray_dict_to_job(job_dict)
        Utils.set_seed(seed)

        train_subset, val_subset = make_split(self.train_ds, job.split)
        if train_subset is None:
            train_subset = self.train_ds
        if val_subset is None:
            val_subset = train_subset

        model = Registries.get_model(
            job.model,
            n_classes=self.n_classes,
            in_shape=self.in_shape,
            dataset=job.dataset,
        ).to(self.device)

        use_pin = self.device.type == "cuda"
        w_init = Utils.make_worker_init_fn(seed)
        mp_ctx = "fork" if self.num_workers > 0 else None
        train_loader = DataLoader(
            train_subset, batch_size=job.batch_size, shuffle=True,
            num_workers=self.num_workers, pin_memory=use_pin,
            persistent_workers=(self.num_workers > 0),
            worker_init_fn=w_init, multiprocessing_context=mp_ctx,
        )
        val_loader = DataLoader(
            val_subset, batch_size=job.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=use_pin,
            persistent_workers=(self.num_workers > 0),
            worker_init_fn=w_init, multiprocessing_context=mp_ctx,
        )

        opt_kwargs = dict(job.optimizer_kwargs)
        match job.optimizer.lower():
            case "sgd":   opt = optim.SGD(model.parameters(), lr=job.lr, **opt_kwargs)
            case "adam":  opt = optim.Adam(model.parameters(), lr=job.lr, **opt_kwargs)
            case "adamw": opt = optim.AdamW(model.parameters(), lr=job.lr, **opt_kwargs)
            case _: raise ValueError(f"Unsupported optimizer: {job.optimizer}")

        scaler = (
            torch.amp.GradScaler("cuda")
            if (job.amp and self.device.type == "cuda") else None
        )
        crit = nn.MSELoss() if job.task == "regression" else nn.CrossEntropyLoss()

        train_size = len(train_subset)
        t0 = time.time()
        for epoch in range(job.epochs):
            model.train()
            for x, y in train_loader:
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                if scaler is not None:
                    with torch.amp.autocast(self.device_type):
                        out = model(x)
                        if job.task == "regression":
                            out = out.squeeze(-1)
                        loss = crit(out, y)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    out = model(x)
                    if job.task == "regression":
                        out = out.squeeze(-1)
                    loss = crit(out, y)
                    loss.backward()
                    opt.step()
            print(f"[{job.job_id}] epoch {epoch+1}/{job.epochs}", flush=True)

        total_time_s = time.time() - t0
        train_metrics = _evaluate(model, train_loader, self.device, task=job.task)
        val_metrics   = _evaluate(model, val_loader,   self.device, task=job.task)

        result = {
            "job_id": job.job_id,
            "exp_id": job.exp_id,
            "config": {
                "dataset": job.dataset, "model": job.model,
                "batch_size": job.batch_size, "epochs": job.epochs,
                "lr": job.lr, "amp": job.amp,
            },
            "total_time_s": total_time_s,
            "total_samples": train_size * job.epochs,
            "throughput_sps": (train_size * job.epochs) / total_time_s,
            "gpu_util_mean": None, "gpu_util_max": None,
            "vram_peak_mb": None, "energy_j": None,
            "final_train_loss": train_metrics["loss"],
            "final_train_acc":  train_metrics["acc"],
            "final_val_loss":   val_metrics["loss"],
            "final_val_acc":    val_metrics["acc"],
            "gpu_samples": [],
            "env": HardwareInfo.get_env_info(gpu_index=self.gpu_index),
            "seed": seed,
        }

        # Liberar model (el dataset y CUDA context se mantienen en el actor)
        del model, opt, scaler, train_loader, val_loader
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return result
```

### `_execute_tasks` modificado

```python
def _execute_tasks(self, jobs, gpu_index, seed, effective_nw,
                   eff_parallel, cpu_per_trial):
    import ray
    from ray.util import ActorPool

    if not self._USE_ACTOR_POOL:
        # ── Fallback: cold tasks (comportamiento original) ─────────────
        remote_fn = ray.remote(_ray_task_worker).options(
            num_gpus=1.0 / eff_parallel, num_cpus=0.5
        )
        job_dicts = [_job_to_ray_dict(j, seed + i, gpu_index)
                     for i, j in enumerate(jobs)]
        return ray.get([remote_fn.remote(jd, effective_nw, eff_parallel)
                        for jd in job_dicts])

    # ── ActorPool: actores precalentados ───────────────────────────────
    actors = [
        _TrainActor.options(num_gpus=1.0 / eff_parallel, num_cpus=0.5)
            .remote(jobs[0].dataset, gpu_index, effective_nw, eff_parallel)
        for _ in range(eff_parallel)
    ]
    pool = ActorPool(actors)
    job_dicts = [_job_to_ray_dict(j, seed + i, gpu_index)
                 for i, j in enumerate(jobs)]
    try:
        results = list(pool.map(lambda a, jd: a.run.remote(jd), job_dicts))
    finally:
        for a in actors:
            ray.kill(a)
    return results
```

### Flag de fallback en `RayExecutor`

```python
class RayExecutor(ExecutionStrategy):
    _USE_ACTOR_POOL: bool = True   # ← nueva línea, junto a los otros constants
    ...
```

---

## Cambios en imports (`experiments/executors.py`)

### Agregar
```python
from helpers.splitting import make_split          # nueva
```

### Modificar import existente de helpers.training
```python
# Antes:
from helpers.training import JobSpec, train_one
# Después:
from helpers.training import JobSpec, train_one, _evaluate
```

### Agregar imports usados en _TrainActor (ya presentes a nivel módulo en executors.py, verificar)
- `torch`, `torch.nn`, `torch.optim`, `torch.utils.data.DataLoader` — ya importados
- `time` — ya importado
- `HardwareInfo` — verificar si ya está importado

---

## Lo que NO cambia

- `_ray_task_worker` — se preserva (usada en el fallback)
- `_execute_tune` (path HPO) — sin cambios; `reuse_actors=True` ya hace warm actors
- `_estimate_parallelism` — sin cambios
- `helpers/training.py` — sin cambios
- Schema del resultado dict — idéntico al de `train_one()`

---

## Verificación

### 1. Correctitud (mismas seeds → mismos resultados)
```bash
# Con flag True y False, comparar final_val_acc en E01 (K=3)
python -m experiments.cli --exp E01 --executor ray
# Luego togglear _USE_ACTOR_POOL = False y repetir
# Los final_val_acc deben coincidir (mismas seeds)
```

### 2. Performance (medir mejora)
```bash
# E01 (medium, K=3) y E06 (small, K=15) — 3 runs cada uno
python -m experiments.cli --exp E01 --executor ray
python -m experiments.cli --exp E06 --executor ray
# Comparar T_group vs runs anteriores en master_groups.csv
```

### 3. Estabilidad de memoria
```bash
# E06 K=15: verificar que vram_peak_mb no crece run a run
# GPUMonitor del grupo debe mostrar perfil estable
```

### 4. Regresión completa
```bash
bash scripts/run_ray.sh
# Verificar 15 filas nuevas en master_groups.csv y 87 en master_individual.csv
```

---

## Riesgos

| Riesgo | Probabilidad | Mitigación |
|--------|-------------|------------|
| Memory leak entre jobs | Media | `del model; empty_cache()` al final de `run()` |
| Actor crash (OOM o excepción) | Baja | `ActorPool.map()` propaga la excepción; fallback flag para rollback |
| `_evaluate` es función privada | Baja | Es pública a nivel módulo en training.py (no tiene `__all__`); importar directamente |
| Dataset en memoria × `eff_parallel` actores | Media | Mismo dataset object, torchvision cachea internamente; similar al caso cold donde cada task lo cargaba |
