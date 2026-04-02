# Changelog

All notable **design changes** are documented here, in reverse chronological order.
Results, formatting, and paper additions are not recorded.

---

## [Unreleased] — branch `main`

### `helpers/training.py`
- **`TrainActor`, `job_to_ray_dict`, `ray_dict_to_job` consolidated here.** These three Ray-specific helpers lived in `experiments/executors.py`, tightly coupling the executor module to Ray internals. Moving them into `helpers/training.py` alongside `TrainingManager` means all training logic — sequential and actor-based — lives in one place, and `executors.py` only orchestrates scheduling.
- **`_run_training_loop()` extracted as a shared inner loop.** Previously `TrainingManager.train_one()` (used by seq/MPS) and `TrainActor.run()` (used by Ray) both contained an independent epoch loop with diverging behaviour. Extracting the loop into a single function eliminates the duplication and ensures both paths behave identically.

### `experiments/executors.py`
- **`_build_group_metrics()` extracted to `ExecutionStrategy`.** Both `MPSExecutor` and `RayExecutor` independently assembled the same group-level metrics dict. The duplicated logic is now a single static method on the base class, making the output schema a single source of truth.

### `helpers/hardware.py`
- **Hardware reads cached once per `optimize_cluster_layout` sweep.** `/proc/meminfo`, NVML free VRAM, and `cpu_count` were previously re-read on every inner iteration of the `num_workers` sweep (~34 iterations). They are now read once before the loop and passed as `_cached_*` arguments to `estimate_max_parallel()`. This is correct because hardware state does not change mid-sweep, and eliminates ~34 redundant syscalls per executor invocation.
- **Object store fixed at 78 MB (Ray minimum).** The previous formula (`max(256, min(512, ram * 0.05))`) over-allocated up to 512 MB of RAM to Ray's object store. Job dicts are ~1 KB each, so the minimum is sufficient; the reclaimed RAM increases the budget available for concurrent workers.
- **DataLoader LRU cache key narrowed to `(batch_size,)`.** The previous key `(batch_size, split)` caused a cache miss — and therefore persistent-worker teardown and respawn — on every CV fold, even when the DataLoader configuration was identical. The new key matches on batch size alone; on a hit, the `.dataset` attribute is swapped in-place on the cached loader. This preserves persistent workers across folds and saves ~200–400 ms per fold on E07–E11.
- **`torch.cuda.empty_cache()` skipped when `eff_parallel == 1`.** When only one actor runs on the GPU it holds the full VRAM budget, so cache eviction between jobs is unnecessary and just adds latency.

---

## 2026-03-18 — `da0a3ba`

### `experiments/executors.py`
- **MPSExecutor: batch → pool scheduling.** Replaced the fixed-batch loop (launch `eff_parallel` processes, wait for all, repeat) with a streaming pool: a new process is spawned as soon as any slot frees, eliminating idle time caused by batch-level stragglers.
- **RayExecutor: per-workload dispatch (tasks vs Tune).** Ensemble/CV now use `ray.remote` tasks (Ray Core); HPO uses Ray Tune grid search. Detection is automatic via `_is_hpo()` (checks whether `lr` or `batch_size` varies). This avoids unnecessary Tune overhead for stateless workloads and gives HPO native per-trial resource accounting.
- **RayExecutor: two-pass RAM estimation via `optimize_cluster_layout`.** Ray head overhead is measured at runtime (RAM before/after `ray.init()`). Pass 1 estimates preliminary concurrency with head-only overhead; pass 2 adds per-worker overhead (`eff_parallel × 150 MB`) and re-optimises. A static constant was inaccurate across environments.
- **`--num-workers` CLI flag removed.** DataLoader worker count is now fully automatic — determined by `optimize_cluster_layout` together with `max_parallel`. Removing the flag prevents users from inadvertently over-allocating RAM.

### `helpers/hardware.py`
- **`optimize_cluster_layout()` introduced.** DataLoader workers and parallel jobs compete for the same RAM budget — a fixed worker count can over-allocate (OOM) or under-allocate (idle CPU). The new function jointly optimises `(max_parallel, num_workers)` by iterating over all feasible worker counts, calling `estimate_max_parallel()` at each, and selecting the config that maximises parallel jobs first, then DataLoader workers. Both `MPSExecutor` and `RayExecutor` now use this instead of a hardcoded `min(4, cpu_count)`.

---

## 2026-03-02 — `525075c`
**feat: Add experiment size categorization**
- `size` field (`small` / `medium` / `large`) added to `registry/experiments.json` and propagated to `master_groups.csv` via `cli.py`. Size is based on single-job VRAM relative to T4 (15 GB): small < ~500 MB (MLP, SimpleCNN, MobileNetV3-Small), medium ~2 GB (ResNet18), large ~5 GB (ResNet50). Enables filtering and grouping in analysis without re-reading experiment configs.

---

## 2026-02-26 — `bf3045d`
**feat: Replace `training` workload type with `ensemble`; add regression support**
- Workload type renamed from `training` to `ensemble` across configs, CLI, and workload classes to accurately reflect the semantics (committee learning with different seeds, not generic training).
- `JobSpec` and `train_one()` extended with `task` field (`classification` / `regression`). Added CalHousing regression dataset and MLP regression model. Classification uses CrossEntropyLoss; regression uses MSELoss with standardised targets.

---

## 2026-02-17 — `73d9a44`
**refactor: Introduce Strategy pattern architecture; unify registry**
- `ExperimentRunner` introduced in `experiments/cli.py` as the main orchestrator. Replaces the ad-hoc functions `exec_sequential`, `exec_multiproc`, `exec_ray` with a Strategy pattern: `ExperimentRunner` holds a `WorkloadStrategy` and an `ExecutionStrategy`, both injected at runtime based on CLI flags.
- `WorkloadStrategy` ABC with three implementations: `TrainingWorkload`, `CVWorkload`, `HPOWorkload` — each responsible for generating `JobSpec` lists for their workload type.
- `ExecutionStrategy` ABC with `SequentialExecutor`, `MPSExecutor`, `RayExecutor` implementations.
- `helpers/train_core.py` renamed to `helpers/training.py`; `helpers/hpo.py` merged into `experiments/workloads.py`.
- `registry/` directory introduced: `experiments.json` and `ram_profiles.json` extracted from code into declarative config files. `Registries` class loads them at import time.
- `parse_search_space()` CLI helper removed; HPO grid is now fully defined in `experiments.json`.

---

## 2026-02-12 — `74a49bd`
**feat: Group-level GPU monitoring for MPSExecutor; per-job monitoring disabled for parallel runs**
- `GPUMonitor` is now started at group level (device-wide) for `MPSExecutor` runs, replacing the previous approach of summing per-job `energy_j` values. Since multiple processes share the GPU simultaneously, device-level sampling is the only accurate way to measure concurrent energy consumption and utilisation.
- `monitor_gpu=False` passed to `train_one()` inside MP workers to avoid conflicting per-job NVML queries.
- `gpu_util_mean`, `gpu_util_max`, `vram_peak_mb`, and `energy_group` in `master_groups.csv` now reflect device-wide measurements for `mp` runs (previously only `energy_group` was populated, via sum).

---

## 2026-02-10 — `4ac3fab`
**feat: First RayExecutor; `SplitSpec` introduced for data splitting**
- Initial `RayExecutor` using `ray.get` over `ray.remote` tasks. Concurrency estimated via `estimate_max_parallel()` with a fixed `num_workers`; jobs submitted all at once, Ray auto-queues based on fractional GPU allocation.
- `SplitSpec` dataclass introduced in `helpers/splitting.py` to encapsulate split configuration (`kind`, `split_id`, `seed`, `k`, `holdout`) and `make_split()` factory. Previously each workload handled data splitting ad-hoc; `SplitSpec` makes the split definition part of `JobSpec` and reproducible via seed.

---

## 2026-02-10 — `dffcd1b`
**chore: Centralize logging; unify HPO into `helpers/hpo.py`**
- `print()` calls replaced with `logging` throughout. Ray and Ray Tune loggers set to `ERROR` level to suppress scheduler/resource chatter.
- HPO search logic (grid search, random search, search space parsing) unified into `helpers/hpo.py`, removing duplicated logic scattered across CLI and workload files.

---

## 2026-02-08 — `f25bfec`
**feat: Introduce `estimate_max_parallel()`; MPS always-on**
- `helpers/hardware.py` introduced with `estimate_max_parallel()` and `GPUMonitor`. The function evaluates three bottlenecks — CPU cores (with 2× oversubscription), RAM, and VRAM — and returns the minimum. Previously, `max_parallel` was set by the user via CLI; this makes it data-driven and OOM-safe.
- `use_mps` flag removed from `MPSExecutor`. MPS is now always enabled when `MPSExecutor` runs; there is no non-MPS parallel mode. `MPSManager.start()` failure is fatal (raises `RuntimeError` instead of silently continuing).
- `GPUMonitor` added: background thread sampling NVML for GPU utilisation, VRAM, and power at configurable intervals. Used by `SequentialExecutor` (per-job) from this commit.

---

## 2026-01-07 — `7d2f299`
**Initial commit**
- Project scaffolding: experiment registry, `helpers/training.py`, `SequentialExecutor`, initial CLI with `--exp`, `--exec`, `--k`, `--search-space` flags.
