---
name: profile-ram
description: How to profile, read, update, and validate RAM/VRAM profiles in the Tesina project. Use this skill when re-running the profiler, interpreting ram_profiles.json, checking what RAM fields each executor uses, simulating how profile changes affect computed layouts (fugue simulate), or debugging why max_parallel changed after a re-profile. Triggers on "perfilar RAM", "re-profile", "actualizar perfiles", "ram_profiles", "fugue simulate", "simular layouts", "cuánta RAM usa", or questions about executor-specific memory overhead.
---

# RAM Profiling

## Overview

RAM profiles are empirical measurements of the host-memory cost per training job, stored in `registry/ram_profiles.json`.

**The repository has no profiles right now.** The ones from the campaign lacked the
process-VRAM and `_host` fields, so the estimator could never use them, and the file
was removed. It comes back when the pairs are re-profiled on the T4 and the L4;
`fugue profile` creates the file and its directory. Until then every parallel run
launches all its jobs at once, with a warning.
The file is nested two levels deep: the GPU slug first (`nvidia-t4`, `nvidia-l4`, … — see `HardwareInfo.get_gpu_key()`), then `"{model}__{dataset}"`. Each bucket may also hold a reserved `"_host"` key with the machine-level measurements. `Registries.PROFILES` resolves the active card's pairs and hands back that flat dict (without `_host`, which `Registries.HOST` returns), so an entry written at the top level never resolves, and a card with no bucket gets an empty one rather than another card's numbers.
Each profile carries executor-specific fields used by `optimize_cluster_layout()` to decide how many jobs can run in parallel.

They are optional: an unprofiled pair runs with every job launched at once and a
warning, and `--max-parallel N` caps that by hand. Profiling is what turns that
trial and error into an estimate — it is not what makes a run possible.

---

## Profile fields

| Field | Executor | Compile | How measured | Description |
|-------|----------|---------|--------------|-------------|
| `vram_mb` | all | no | subprocess | Peak GPU VRAM per job |
| `ram_mb` | MPS | no | N-process sequential | First-process cold cost (libs from disk) |
| `ram_mb_marginal` | MPS | no | N-process sequential | Warm marginal per additional process |
| `ram_mb_compiled` | MPS | yes | N-process sequential | First-process cold cost with `torch.compile` |
| `ram_mb_marginal_compiled` | MPS | yes | N-process sequential | Warm marginal per additional compiled process |
| `ram_mb_ray` | Ray | no | N-actor sequential | Per-actor cost, clamped to `≥ ram_mb` |
| `ram_mb_ray_marginal` | Ray | no | N-actor sequential | Warm marginal per additional Ray actor |
| `ram_mb_ray_compiled` | Ray | yes | **N-actor concurrent** | True peak per actor when N compile simultaneously |
| `ram_mb_ray_marginal_compiled` | Ray | yes | — | Written as `null` — compiled Ray uses the uniform model. Older entries in the committed file still carry a number; it is dead data (see below) |
| `vram_process_mb` | Ray, unified | no | subprocess, NVML | VRAM the process holds outside PyTorch's allocator: NVML's figure for the pid minus `memory_reserved`, at peak. Context, modules, cuBLAS/cuDNN handles |
| `vram_process_compiled_mb` | Ray, unified | yes | subprocess, NVML | The same for a compiled run, which also loads Triton/Inductor modules there |
| `vram_process_mps_mb` | MPS | no | subprocess as MPS client | The same, under the MPS daemon the profiler starts. Kept only if the process was confirmed a client: EXCLUSIVE_PROCESS in effect, or the MPS server listed by NVML |
| `vram_process_mps_compiled_mb` | MPS | yes | subprocess as MPS client | The same for a compiled run |

Every `ram_mb_ray*` figure is the **whole actor** (its Python process, Ray's core
worker and the job): its baseline is taken after `ray.init` and before the actor
starts. Only the head node is apart, in `_host`.

### Host section (`"_host"` in each GPU bucket)

| Field | Executor | How measured | Description |
|-------|----------|--------------|-------------|
| `ram_worker_mb` | all | spawned process, fork DataLoader, 2 workers | RAM per DataLoader worker. The largest over the pairs measured; a filtered run can only raise it |
| `ram_ray_head_mb` | Ray | MemAvailable across `ray.init` | Ray's head node, paid once per group |
| `vram_mps_server_mb` | MPS | NVML's figure for `nvidia-cuda-mps-server` while a client trains | The MPS server, paid once per group |

If MPS cannot be started (no root, no `nvidia-cuda-mps-control`), the MPS pass is
skipped with a warning and no MPS field is written. The file is saved after each
phase, so a later failure keeps what was measured before it.

Every figure has the `--margin` applied. A pair or host section that lacks a field
an executor needs is **incomplete** for it: that executor runs the group with every
job at once and a warning that names the missing fields, exactly as with no
profile. Profiles from before these fields existed are incomplete until re-profiled.

### Why two different methods for Ray compiled?

Ray actors are pre-warmed **all at once** by Tune. When `compile=True`, all N actors compile on their first forward pass simultaneously, spawning N sets of triton daemon subprocesses. Sequential profiling can't capture this:

- Sequential: proc1 compiles → daemons terminate → proc2 compiles → ... → underestimates peak
- **Concurrent**: all N compile at the same time → `ram_per_actor = total_drop / N` → correct peak

### How the estimator uses these fields (`src/fugue/core/executors/base.py`)

`ExecutionStrategy.resolve_layout()` turns a complete profile into `(concurrent_units, num_workers)`; `missing_profile_fields()` is the completeness check, and the per-executor RAM field choice below is made by the small `_*_ram_*` static helpers in the same module (e.g. `_ray_ram_marginal`).

| Case | Field used | Model |
|------|-----------|-------|
| MPS base | `ram_mb` + `ram_mb_marginal` | Two-value if `marginal < first`, else uniform |
| MPS compiled | `ram_mb_compiled` + `ram_mb_marginal_compiled` | Two-value if `marginal < first`, else uniform |
| Ray base | `ram_mb_ray` + `ram_mb_ray_marginal` | Two-value if `marginal < first`, else uniform |
| Ray compiled | `ram_mb_ray_compiled` | **Always uniform** — `_ray_ram_marginal` returns `None` for compiled |

### ModelSpec (`src/fugue/helpers/registries.py`)

All fields are loaded via `ModelSpec._KNOWN_FIELDS` filter. Executors read directly from `Registries.PROFILES` dict (not `ModelSpec`) for marginal fields.

---

## Profiler (`src/fugue/profiling/profile_resources.py`)

### Three profiling strategies

**`profile_subprocess_n(cfg, gpu, n, compile_)`** — MPS, sequential with sampler
- Drops page cache before proc1 (cold start)
- Launches procs one by one; each pauses at peak via `hold_queue` before cleanup
- All procs stay alive until all are sampled (incremental MemAvailable deltas)
- `_MemSampler` at 100ms captures triton daemons even if they die before hold_queue pause
- Returns `ram_first_mb`, `ram_marginal_mb`, `costs_mb`

**`profile_ray_actor_n(cfg, gpu, n, compile_)`** — Ray base, sequential
- Drops page cache after `ray.init` (limited effect — head keeps libs in RSS)
- Launches actors one by one, samples MemAvailable after each
- Used only for base (non-compiled) Ray profiles
- Ray-first is unreliable → profiler invariant clamps `ram_mb_ray ≥ ram_mb`

**`profile_ray_concurrent(cfg, gpu, n, compile_)`** — Ray compiled, concurrent
- Launches all N actors simultaneously
- `_MemSampler` runs during concurrent training (compilation + first epochs)
- `ram_per_actor = (baseline − min_MemAvailable) / n`
- Captures the true peak: N actors compiling simultaneously, all `.so` files mapped

### Running the profiler

```bash
# Full re-profile (all 8 model-dataset combos)
sudo venv/bin/fugue profile --gpu 0 --n 3

# Single config (fast validation)
sudo venv/bin/fugue profile --gpu 0 --n 3 \
  --filter mobilenet_v3_small__cifar100

# For Ray compiled, use N matching the real experiment K
sudo venv/bin/fugue profile --gpu 0 --n 9 \
  --filter mobilenet_v3_small__cifar100
```

`sudo` is required for `drop_caches` (cold start measurement for MPS).

### Invariants enforced after Phase 2

```python
ram_mb_ray         = max(measured_ray,   ram_mb)
ram_mb_ray_marginal = max(measured_marg, ram_mb_marginal)
ram_mb_ray_compiled = max(concurrent_per_actor, ram_mb_compiled)
ram_mb_ray_marginal_compiled = None  # always
```

The last one is what the profiler writes today (`src/fugue/profiling/profile_resources.py`), but it is not what the whole committed file looks like: entries measured before that invariant landed still hold a number — every `nvidia-t4` pair, plus `lenet__mnist` under `nvidia-l4`. They are inert. `_ray_ram_marginal()` returns `None` whenever `compile_mode` is set, so the estimator never reads the field for compiled Ray no matter what the JSON says. Re-profiling a pair replaces the stale number with `null`; don't treat a leftover value as a measurement.

---

## Simulating layout impact (`fugue simulate`)

```bash
fugue simulate                            # what today's profiles give on this box
fugue simulate --against /tmp/new.json    # what a candidate set would change
```

Runs the real estimator — the same `optimize_cluster_layout` the executors call
— over both profile sets and prints `Jobs`/`Work` now, `Jobs'`/`Work'` after,
and `dJ`, per (experiment, executor, compile). A pair missing from the candidate
file prints `---`, not a zero: a gap in a re-profile is not an unchanged layout.

Nothing is hardcoded: profiles (with their `_host` section) come from
`ram_profiles.json`, experiments and K from the registry and the workloads,
hardware from the machine. To ask about a different box, state it:
`--cpus 8 --ram 26500 --vram 15000`. A layout an incomplete profile could not
estimate is starred: it is the executor's fallback, every job at once.

### Workflow: re-profile → simulate → commit

```
1. sudo venv/bin/fugue profile [--filter KEY] [--n N] --output /tmp/new.json
2. fugue simulate --against /tmp/new.json     # review dJ before adopting them
3. Copy /tmp/new.json over registry/ram_profiles.json and commit it
```

---

## Debugging

| Symptom | Cause | Fix |
|---------|-------|-----|
| `marginal ≈ first` for MPS | drop_caches failed (no sudo) | Run with `sudo` |
| `marginal = 0` for all procs | Old bug: "done" sent before next proc started | Fixed in current code |
| Ray compiled OOM despite estimate | Sequential profiler missed concurrent compile spike | Use `profile_ray_concurrent` with `--n K` |
| `ram_mb_ray` anomalously low | Ray head keeps libs in RSS → invariant clamps it | Expected behavior, invariant handles it |
