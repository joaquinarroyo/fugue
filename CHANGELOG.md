# Changelog

All notable **design changes** are documented here, in reverse chronological order.
Results, formatting, and paper additions are not recorded.

---

## [Unreleased] — branch `main`

### `figs/i18n.py` (new file)
- **Central string registry for all user-visible text in plots and tables.** All axis labels, titles, plot annotations, table captions, column headers, and size group labels are keyed in a single `_PLOT` / `_TABLE` dict. `pt(key)` returns the matplotlib string for the active language; `tt(key)` returns the LaTeX string. Centralising strings here means each plot/table function is language-agnostic — it calls `pt()`/`tt()` without knowing the current language.
- **`set_lang(lang)` switches the module-level language globally.** Both `gen_all_plots.py` and `gen_tables.py` call `set_lang()` once at startup based on `--lang`. All subsequent `pt()`/`tt()` calls in the same process resolve to the chosen language without any argument threading.

### `figs/gen_all_plots.py`
- **`--lang {es,en}` flag added (default `es`).** Passes through to `set_lang()` before any plot or table is generated, so the full output — every PNG title, axis label, and `table.pdf` caption — is produced in the requested language in a single run.

### `figs/plotter.py`
- **`_bar_plot()` gains a `log_scale` parameter.** Wallclock, throughput, energy, energy efficiency, and VRAM plots now use logarithmic y-axis to keep small values (e.g. 15 s) visible alongside large ones (e.g. 2000 s). Setting the scale correctly requires: flooring bar values to `1e-3` instead of `0`, using multiplicative label offsets (`h * 1.04`) instead of additive, and setting `ylim` multiplicatively (`y_max * 3`) to prevent bars from being clipped (the "striped bar" rendering artefact).
- **Ylim computed after all bar tops are known.** Previously, `ax.set_ylim()` was set before labels were positioned, so tall bars or high error bars caused matplotlib to stripe/clip the rendered bar. The fix collects every `bar.get_height() + err` value during the drawing loop, then sets `ylim` with headroom in a single call after the loop. `clip_on=False` is also set on value labels so they are never hidden by the axes bounding box.
- **All plot labels routed through `pt()`.** Every `set_xlabel`, `set_ylabel`, `set_title`, legend label, and annotation string now calls `pt(key)` from `figs.i18n` so plots respect the active language.

### `figs/gen_tables.py`
- **Static `SIZE_LABEL_CASE1/2` dicts replaced by `_size_labels_base()` / `_size_labels_hpo()` functions.** Labels were hardcoded Spanish strings; the functions now call `tt()` so table size-group headings switch language with `set_lang()`.
- **All table strings (column headers, captions, legends, series notes) routed through `tt()`.** Eliminates the last hardcoded Spanish strings from the LaTeX generator and makes both `gen_base_tex()` and `gen_hpo_tex()` fully language-agnostic.

### `figs/` module (replaces `plots/`)
- **`plots/` module replaced by `figs/` with a 4-comparison output structure.** The old module produced 2 undifferentiated comparison sets with plots and tables in separate directories. The new module produces 4 named subfolders — `base_nocompile`, `base_compile`, `hpo_nocompile`, `hpo_compile` — each containing the full set of 8 plot PNGs and a `table.pdf` for that comparison. Co-location means every comparison is self-contained: opening one subfolder gives the complete picture without cross-referencing other directories.

- **`gen_all_plots.py` master script: CSVs loaded once, all 4 comparisons in one pass.** Previously, table and plot scripts were run independently, each re-reading `master_groups.csv` and `master_individual.csv` from disk. The master script calls `load_data()` once at startup and passes the resulting DataFrames to both the plot functions and table loaders. Avoids redundant I/O when regenerating all outputs.

- **`_slice()` always preserves seq rows regardless of the compile filter.** Sequential runs were never re-executed with `torch.compile`, so filtering on `compile=True` would drop the seq baseline entirely. `_slice()` applies the compile mask only to non-seq executors (`executor == baseline_executor` bypasses the filter), keeping seq as a valid wall-clock reference for both compile variants without requiring a separate run.

- **Dynamic LaTeX column generation in `gen_tables.py` via `BASE_PARALLEL` and `HPO_BASE_SERIES` constants.** Previously the LaTeX `tabular` column spec and `\cmidrule` spans were hardcoded; adding a new executor required manually editing column counts, header strings, and footnotes. `_base_colspec()` and `_base_header()` now derive column widths and cmidrule ranges programmatically from the `BASE_PARALLEL` list. Similarly, `_hpo_colspec()` and `_hpo_header()` derive from `HPO_BASE_SERIES + HPO_EXTRA_SERIES`. Adding UnifiedNN requires only appending a tuple to the relevant constant — no LaTeX editing.

- **`_make_latex_document()` helper factors out repeated document wrapper.** Both `gen_base_tex()` and `gen_hpo_tex()` independently assembled the same `\documentclass` + `\begin{document}` + `\begin{preview}` + `\end{preview}` + `\end{document}` wrapper, differing only in paper dimensions. The helper takes a `body` list and `(width, height)` parameters, eliminating the duplication and making paper size a single call-site decision.

---

## 2026-04-25 (later)

### `experiments/unifiednn.py`
- **Three-path dispatcher inside `UnifiedNNExecutor`.** The original two-path split (`ensemble` vs round-robin per-model) made CV/HPO ~33% slower than MPS because the round-robin loop dispatched K forwards per step with no kernel-level parallelism. The new layout adds a "homogeneous" middle path: when all jobs in a CV/HPO group share `dataset`, `model`, `batch_size`, `task`, `amp` and `optimizer` (a guarantee for CV; condition-dependent for HPO), the trainer stacks one batch per sub-model, runs a single fused `MultiModel.forward_per_sub`, computes per-sub-model losses, aggregates them as a sum so one `backward` populates each sub-tree's gradients, and applies K independent `optimizer.step()` calls.  Heterogeneous HPO (e.g. search space varying `batch_size`) falls back to the round-robin path.  The chosen path is logged at run start.
- **`MultiModel` now dispatches each sub-model on its own `torch.cuda.Stream`.** Streams are created lazily on first device access and used by `forward`, `forward_per_sub` and the new `forward_per_sub_subset`.  A device-wide synchronisation precedes the final `torch.stack` so autograd sees fully materialised outputs.  This lets the CUDA scheduler interleave kernel launches of independent sub-models that would otherwise serialise on the default stream — modest gain on large kernels (ResNet50), more visible on small ones (MobileNetV3, SimpleCNN).  Applied uniformly across the three trainer paths.
- **`can_unify_homogeneous()` selector.** Single function that determines whether the homogeneous fast path applies; called once by `UnifiedNNExecutor.execute` to pick the trainer.  Keeps the per-model trainer as the safety net so heterogeneous HPO still runs (single process, no inter-process duplication, just no fused forward).

### `docs/specs/spec_unifiednn_executor.md`
- **Spec extended with an "Optimizaciones aplicadas" section** that narrates, in plain Spanish, the four design adjustments made on top of the initial implementation (shared estimator, fused forward for homogeneous CV/HPO, CUDA streams, compilation cache). The intent is to leave a paper-trail for the thesis and for future readers of the codebase about *why* the executor has the shape it has, not just *what* it does.

---

## 2026-04-25

### `experiments/unifiednn.py` (new)
- **Two-mode framework-level trainer module created.** `MultiModel` + `MultiLoss` + `UnifiedTrainerEnsemble` implement the POC-style ensemble path: N sub-models wrapped in a single `nn.Module`, one forward over the same batch, sum-of-losses backward, one shared optimizer. `UnifiedTrainerPerModel` implements the paper-style path (Taki et al., arXiv:2408.01331): each sub-model owns its DataLoader/optimizer/AMP scaler/loss, advanced batch-by-batch in round-robin so CUDA kernels overlap inside one process. The split is necessary because CV needs distinct splits per job and HPO needs distinct lr/batch_size — both incompatible with the MultiModel "same X" assumption.
- **`evaluate_per_model()` reports per-sub-model loss/acc.** For classification, indexes into the stacked output `yp[i]` and aggregates CE-loss + argmax accuracy. For regression, returns R² to match `TrainingManager._evaluate`. Lets every sub-model produce its own row in `master_individual.csv` even though they trained jointly.
- **Round-robin loop preserves per-job termination.** `epochs_done[i]` and `finish_times[i]` are tracked separately; sub-models exit `active` when they hit their `job.epochs`, while the others keep running. This matters for HPO where trials with different `epochs` would otherwise force the slowest pace on everyone. `total_time_s` per job records the sub-model's own finish time, not the group wall-clock — so per-job throughput reflects the unified-execution window for that specific run.
- **VRAM/RAM/CPU-bounded sub-grouping handled by `optimize_cluster_layout`.** When `K_total > layout["jobs"]`, the executor pools the jobs into sub-groups and runs them sequentially — same pattern as `MPSExecutor` when `eff_parallel < K`. Reusing the same estimator MPS/Ray use (instead of an UnifiedNN-specific one) keeps capacity decisions comparable across executors.

### `experiments/executors.py`
- **`UnifiedNNExecutor` placeholder replaced with a type-dispatching implementation.** `execute()` reads `Registries.RUNS[exp_id]["type"]`, picks the corresponding trainer callable (`UnifiedTrainerEnsemble.run` for ensemble, `UnifiedTrainerPerModel.run` for cv/hpo), and forwards to a single `_execute_subgrouped(jobs, gpu_index, seed, trainer)` method that owns the pooling loop, the group-level `GPUMonitor`, and the `_build_group_metrics` call. Keeping pooling and metric assembly in one place — instead of duplicating per phase — means the schema written to `master_groups.csv` is identical to MPS/Ray and any future change applies uniformly.
- **Concurrency and DataLoader workers come from `optimize_cluster_layout`, the same estimator MPS/Ray use.** Initial implementation used a custom `vram_subgroup_size` (VRAM-only) plus `num_workers=0` "to preserve single-process semantics". That mis-identified what UnifiedNN actually preserves — a single CUDA context, not zero CPU helpers — and made CV/HPO 2.7× slower than MPS because each step waited synchronously on CIFAR augmentations. Switching to `optimize_cluster_layout` unifies capacity planning across executors. The two phases call the estimator differently: ensemble passes `vram_mb = profile.vram_mb · K, max_jobs=1` (one real process holds all sub-models), while CV/HPO passes `vram_mb = profile.vram_mb, max_jobs=K` (K-job-equivalent capacity layout). In both cases `ram_mb = _mps_ram(profile)` because UnifiedNN runs in a single process and the marginal-RAM model does not apply. The estimator's `workers` output is used directly — no manual scaling — so the warning about excessive worker processes does not occur.
- **HPO via UnifiedNN bypasses Ray Tune schedulers.** The per-model path runs all trials to completion (FIFO equivalent) — no ASHA/Hyperband/Median early-stopping. Reason: the fairness comparison against `seq` and `mp` already uses naive FIFO; introducing scheduler-driven termination here would conflate framework-level overhead savings with scheduler-driven training-time savings. Schedulers can be added later as a separate variable.

### `scripts/run_unifiednn.sh`
- **Placeholder `exit 1` replaced with the standard E01–E15 runner.** Uses the same selection grammar (`8:`, `8:12`, `1,4,5,6`) and `--compile` flag as `run_baseline.sh` and `run_parallel.sh`. No MPS daemon or compute-mode change required (single-process executor), so the script is shorter than `run_parallel.sh`.

---

## 2026-04-07

### `registry/profile_resources.py`
- **N-process incremental profiler replaces single-process measurement.** `profile_subprocess_n()` and `profile_ray_actor_n()` launch `n` processes/actors sequentially, each pausing at peak memory (before cleanup) while the previous ones stay alive. MemAvailable is sampled once all `n` processes are at peak, giving incremental deltas: `cost[0]` = first-process cold cost, `cost[1..n-1]` = per-additional-process marginal cost (warm page-cache). This separates the one-time library-load cost from the per-job private memory cost.
- **`profile_one()` gains `hold_queue` parameter.** When provided, the function pauses after the training loop (model + optimizer still allocated, before `gc.collect()`/`empty_cache()`) and signals the parent to sample MemAvailable. Previously "ready" was sent after cleanup, so the parent measured the post-GC footprint instead of the training peak.
- **`_drop_page_cache()` introduced; called before the baseline read.** Writes `3` to `/proc/sys/vm/drop_caches` (requires root) so proc1 measures a true cold-start cost (shared libs loaded from disk). Without this, if the profiler parent already had PyTorch in RSS, proc1's "first" cost equalled the marginal, defeating the purpose of the two-value model. **Limitation:** for Ray, the head process loads PyTorch into its own RSS before drop_caches runs, so actor1 still sees warm libs → `ram_mb_ray` (first actor) is unreliable; only `ram_mb_ray_marginal` is trustworthy.

### `registry/sim_layouts.py`
- **Redesigned to compare current vs future profiles with different estimation models.** `current_profiles` holds the single-process executor-specific measurements; `future_profiles` holds N-process incremental measurements with `_marginal` fields. The comparison uses the uniform model for current and the two-value model for future.
- **Two-value estimator added: `N = 1 + floor((usable − first) / marginal)`.** Mirrors `hardware.py` logic exactly, including fallback to uniform when `marginal ≥ first` (noisy measurement). Separate `_estimate_uniform` / `_estimate_two_value` functions replace the single `estimate()`.
- **Simulation finding:** for all E01–E15, the binding constraint is VRAM or K (experiment job count), not RAM. The new two-value model does not change any layout — RAM headroom is sufficient under both models.

### `helpers/hardware.py`
- **`estimate_max_parallel()` gains `ram_marginal_mb` parameter; two-value RAM model.** When `ram_marginal_mb < ram_mb`, the estimator uses `N = 1 + floor((usable − first) / marginal)` instead of the uniform formula. Falls back to uniform when the parameter is absent or ≥ `ram_mb`. Executors pass the marginal from the profile when available.

---

## 2026-04-06

### `registry/profile_resources.py`
- **Executor-specific profilers replace `profile_isolated_pair()`.** `profile_subprocess()` measures MemAvailable delta in a spawned subprocess (matching MPS). `profile_ray_actor()` starts a real Ray actor and measures the per-actor MemAvailable cost (capturing object store, gRPC, CUDA context, and triton caches that subprocesses miss). `profile_unifiednn()` is a placeholder. JSON output now has `ram_mb`/`ram_mb_compiled` (MPS) and `ram_mb_ray`/`ram_mb_ray_compiled` (Ray) — each executor reads its own profiled value.

### `helpers/hardware.py`
- **`estimate_max_parallel()` reverted to uniform model.** The linear marginal model was removed because the real per-actor cost scales non-linearly and cannot be predicted from a 2-process measurement. Instead, each executor provides its own profiled RAM value — the uniform formula `N = usable / (ram_per_job + worker_overhead)` is correct when `ram_per_job` accurately reflects the executor's actual cost.

### `experiments/executors.py`
- **`_mps_ram()` and `_ray_ram()` replace `_ram_from_profile()`.** MPSExecutor reads `ram_mb`/`ram_mb_compiled` (subprocess profile). RayExecutor reads `ram_mb_ray`/`ram_mb_ray_compiled` (Ray actor profile), falling back to subprocess values if Ray profiles are absent.

---

## 2026-04-04 — `a7049fb`

### `registry/profile_resources.py`
- **`profile_isolated()` introduced; subprocess-per-config isolation.** Profiling now spawns a fresh `multiprocessing` subprocess for each `(model, dataset)` configuration, so Python, PyTorch, and CUDA initialisation are measured from a clean state. This matches the actual per-worker memory footprint of a Ray worker and eliminates cross-contamination between configs when profiling in a long-running parent process.
- **`profile_one()` gains `compile_` flag; two-pass profiling loop.** A second profiling pass applies `torch.compile(model)` and records `ram_mb_compiled` alongside the baseline `ram_mb`. The JSON output schema for `ram_profiles.json` now always includes both fields.

### `helpers/registries.py`
- **`ModelSpec.ram_mb_compiled` optional attribute added.** Stores the empirically measured RAM footprint when `torch.compile` is active. Defaults to `None` (falls back to `ram_mb`) so existing profiles without the field remain valid.

### `experiments/executors.py`
- **`RayExecutor` and `MPSExecutor` drop `get_process_rss_mb()` overhead.** The previous RAM budget added the parent process RSS as a per-job overhead. Since profiles are now measured in isolated subprocesses, this double-counting is eliminated; `ram_mb` (or `ram_mb_compiled`) is used directly.
- **`RayExecutor` selects `ram_mb_compiled` for compiled jobs.** When `JobSpec.compile` is set and the profile contains `ram_mb_compiled`, that value is used for concurrency estimation, giving a more accurate parallel-job count for compiled workloads.
- **`RAY_memory_usage_threshold` raised from 0.90 to 0.95.** Tighter RAM profiles (no longer inflated by parent-process RSS) leave enough headroom to safely raise the threshold and reduce unnecessary Ray OOM kill events.

---

## 2026-04-03 — `ec400f2`

### `helpers/training.py`
- **`JobSpec.compile` field added.** A new `compile: bool = False` field enables `torch.compile(model)` before training when the device is CUDA. Applies uniformly to `TrainingManager.train_one()`, `TrainActor.run()`, and `HpoTrainable`. Serialised through `job_to_ray_dict`/`ray_dict_to_job` and persisted to both master CSVs as a new `compile` column. Lets experiments opt in to graph compilation without touching any other field.

- **`TrainActor`, `job_to_ray_dict`, `ray_dict_to_job` consolidated here.** These three Ray-specific helpers lived in `experiments/executors.py`, tightly coupling the executor module to Ray internals. Moving them into `helpers/training.py` alongside `TrainingManager` means all training logic — sequential and actor-based — lives in one place, and `executors.py` only orchestrates scheduling.
- **`_run_training_loop()` extracted as a shared inner loop.** Previously `TrainingManager.train_one()` (used by seq/MPS) and `TrainActor.run()` (used by Ray) both contained an independent epoch loop with diverging behaviour. Extracting the loop into a single function eliminates the duplication and ensures both paths behave identically.

### `experiments/executors.py`
- **`RayExecutor` unified to a single `ActorPool` path.** The former two-path design — `_is_hpo()` detection routing ensemble/CV to `ray.remote` tasks and HPO to `_execute_tune()` — was removed. All workloads (ensemble, CV, HPO) now route through the same pre-warmed `ActorPool` path. This eliminates the overhead asymmetry between the two constants (`_TUNE_HEAD_OVERHEAD_MB = 700` vs `_RAY_HEAD_OVERHEAD_MB = 400`) and removes ~140 lines of duplicated executor logic. `ray_dict_to_job` is no longer imported in `executors.py`.
- **`_make_tune_scheduler()` static factory introduced; `_execute_hpo_with_asha` renamed `_execute_hpo`.** HPO trials now use a configurable Ray Tune scheduler (`fifo`, `asha`, `median`, `hyperband`) instead of ASHA being hardcoded. The factory builds the correct `ray.tune.schedulers` object from a name string and keeps all scheduler-specific imports local, so adding schedulers requires touching only this method.
- **`RayExecutor.__init__(scheduler)` and `--scheduler` CLI flag added.** The trial scheduler is injected at construction time, forwarded to `_execute_hpo`, and persisted to `master_groups.csv` and `group_summary.json` via `_build_group_metrics()`. Enables A/B comparison between scheduling strategies in the same experiment without code changes.
- **ASHA `grace_period` formula changed to `max(2, max_epochs // 2)`.** The previous `min(2, max_epochs)` capped grace at 2 for all run lengths. The new formula scales with job length: 5-epoch HPO runs keep `grace=2` (same aggressive pruning); 10-epoch runs use `grace=5`, reducing false eliminations while still cutting ~20% wall-clock time.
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
