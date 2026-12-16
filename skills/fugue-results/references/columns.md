# fugue CSV schema

The headers below are the ones fugue writes with the built-in strategies and
workloads; a test asserts they match the code. A registered strategy or
workload adds its own declared columns, and an experiment's `record` mapping
adds columns after `mode`.

**master_groups.csv** (34): `group_id, exp_id, executor, compile, compile_mode, drop_last, seed, split_seed, config_id, mode, K, max_parallel, num_workers, scheduler, head_overhead_mb, features, T_group, total_samples, throughput_group, energy_group, gpu_util_mean, gpu_util_max, vram_peak_mb, vram_steady_mb, timestamp, gpu_name, torch_version, cuda_version, nv_driver_version, gpu_compute_mode, gpu_vram_total_mb, cpu_model, cpu_cores, determinism`

**master_individual.csv** (32): `group_id, job_id, exp_id, dataset, model, executor, compile, compile_mode, drop_last, num_workers, split_id, train_frac, total_time_s, total_samples, throughput_sps, gpu_util_mean, gpu_util_max, vram_peak_mb, vram_steady_mb, energy_j, early_stopped, epochs_run, gpu_name, final_train_loss, final_train_acc, final_val_loss, final_val_acc, seed, batch_size, epochs, lr, amp`

## master_groups.csv — one row per group (an experiment under one strategy)

| Column | Meaning |
|---|---|
| `group_id` | Unique id of the group; joins to `master_individual.csv` |
| `exp_id` | Experiment id; `adhoc` (or `--name`) for ad-hoc runs |
| `executor` | Strategy slug: `seq`, `mp`, `ray`, `unified_model`, or a plugin's |
| `compile`, `compile_mode` | `torch.compile` on/off and its mode; mode blank when nothing compiled |
| `drop_last` | Whether the training loader dropped its short last batch (`--keep-last-batch` → False) |
| `seed`, `split_seed` | The run's seeds (`--seed`, `--split-seed`); job *i* trains with `seed + i` |
| `config_id` | Hash of the experiment's definition, ad-hoc flags included (not `record`) |
| `mode` | Workload type: `ensemble`, `cv`, `hpo`, `multi_model`, … |
| `K` | Jobs in the group |
| `max_parallel`, `num_workers` | Concurrency and DataLoader workers actually used |
| `scheduler` | Ray Tune scheduler; blank for other strategies |
| `head_overhead_mb` | RAM charged to Ray's head node when the layout was planned (from the profile); blank when not estimated or not Ray |
| `features` | A strategy's switches as run, e.g. `vf:1,s:0,fl:1`; blank for strategies with none (`seq`, `mp`, `ray`) |
| `T_group` | Wall-clock of the whole group, seconds |
| `total_samples`, `throughput_group` | Samples trained, and `total_samples / T_group` |
| `energy_group` | GPU energy over the group, joules |
| `gpu_util_mean`, `gpu_util_max` | GPU utilisation %. **NaN for `seq`**: it samples per job, so average its individual rows |
| `vram_peak_mb` | NVML device-wide peak over the whole group (contexts, cuDNN search, evaluation included) |
| `vram_steady_mb` | PyTorch reserved peak after the first epoch and before evaluating, summed over concurrent processes; excludes CUDA contexts. Blank for one-epoch jobs |
| `timestamp` | When the row was written, `YYYYMMDD_HHMMSS` (what `--since` compares) |
| `gpu_name` … `cpu_cores` | Execution environment: GPU, torch, CUDA, driver, compute mode, VRAM, CPU |
| `determinism` | `cudnn_benchmark` or `deterministic` (`--deterministic`) |

## master_individual.csv — one row per training job

| Column | Meaning |
|---|---|
| `group_id`, `job_id` | The group it belongs to, and the job within it |
| `dataset`, `model` | What the job trained |
| `split_id`, `train_frac` | Which split (fold, trial) and the share of the training side used |
| `total_time_s`, `total_samples`, `throughput_sps` | The job's own time and throughput |
| `gpu_util_*`, `vram_*`, `energy_j` | Per-job GPU figures where the strategy can attribute them (`seq`); a `unified_model` row carries its whole process |
| `early_stopped`, `epochs_run` | Whether a scheduler (ASHA, …) stopped the trial early, and when |
| `final_train_loss`, `final_train_acc`, `final_val_loss`, `final_val_acc` | Final metrics; "acc" is the task's headline number |
| `seed`, `batch_size`, `epochs`, `lr`, `amp` | The job's hyperparameters |

## Rules when comparing

- Speedup is not stored: `T_group` of `seq` over `T_group` of the strategy, for
  the same `exp_id`, `compile` and `gpu_name`. `seq` rows have no `features`:
  match on it only among rows of the strategy that declares them, where it
  tells one variant from another.
- Never mix `gpu_name` values in one comparison.
- Compare memory on both `vram_peak_mb` and `vram_steady_mb`: one includes
  CUDA contexts (one per Ray actor, shared under MPS, one for the unified
  model), the other does not.
- Older rows may leave newer columns blank (`compile_mode`, `drop_last`,
  `seed`, `config_id`, `determinism`). `--resume` never counts a blank row for
  a compiled cell.
- Adding a column is safe: the writer migrates an older header before
  appending and keeps a `.bak`.
