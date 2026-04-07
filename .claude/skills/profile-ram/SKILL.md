---
name: profile-ram
description: How to profile, read, update, and validate RAM/VRAM profiles in the Tesina project. Use this skill when re-running the profiler, interpreting ram_profiles.json, checking what RAM fields each executor uses, simulating how profile changes affect computed layouts (sim_layouts.py), or debugging why max_parallel changed after a re-profile. Triggers on "perfilar RAM", "re-profile", "actualizar perfiles", "ram_profiles", "sim_layouts", "simular layouts", "cuánta RAM usa", or questions about executor-specific memory overhead.
---

# RAM Profiling

## Overview

RAM profiles are empirical measurements of the host-memory cost per training job, stored in `registry/ram_profiles.json`.
Each profile is keyed by `"{model}__{dataset}"` and carries executor-specific fields used by `optimize_cluster_layout()` to decide how many jobs can run in parallel.

---

## Profile fields

| Field | Executor | Compile | Description |
|-------|----------|---------|-------------|
| `vram_mb` | all | no | Peak GPU VRAM per job (shared across executors) |
| `ram_mb` | MPS / subprocess | no | Host RAM per MPS worker (MemAvailable delta) |
| `ram_mb_compiled` | MPS / subprocess | yes | Host RAM per MPS worker with `torch.compile` |
| `ram_mb_ray` | Ray actor | no | Host RAM per Ray actor (≥ `ram_mb` by invariant) |
| `ram_mb_ray_compiled` | Ray actor | yes | Host RAM per compiled Ray actor |

> **Note:** The current `ram_profiles.json` may be missing `ram_mb_ray` / `ram_mb_ray_compiled` if only Phase 1 of the profiler has been run. `ModelSpec` treats `None` as a fallback to `ram_mb` / `ram_mb_compiled`.

### How `ModelSpec` resolves RAM at runtime (`helpers/registries.py`)

```python
spec.ram_mb                  # always present
spec.ram_mb_compiled         # None → fall back to ram_mb
spec.ram_mb_ray              # None → fall back to ram_mb
spec.ram_mb_ray_compiled     # None → fall back to ram_mb_compiled
```

The executor-specific value is selected inside each `ExecutorStrategy` before calling `optimize_cluster_layout()`.

---

## Profiler (`registry/profile_resources.py`)

### Two-phase design

**Phase 1 — subprocess (MPS):** each config is trained in a fresh `spawn` subprocess. The parent samples `/proc/meminfo`→`MemAvailable` continuously at 200 ms intervals; the minimum observed value gives the peak consumption delta.

**Phase 2 — Ray actor:** same measurement, but the training job runs inside a real Ray actor so actor overhead, object store, Plasma, triton `.so` caches, and CUDA context are all captured.

### Invariant enforced after Phase 2

```python
ram_mb_ray = max(ram_mb_ray, ram_mb)             # Ray actor ≥ subprocess
ram_mb_ray_compiled = max(ram_mb_ray_compiled, ram_mb_compiled)
```

### Running the profiler

```bash
source venv/bin/activate

# Full re-profile (both phases, writes registry/ram_profiles.json)
python -m registry.profile_resources

# Custom output path or safety margin
python -m registry.profile_resources --output registry/ram_profiles.json --margin 1.1 --gpu 0
```

The `--margin` flag multiplies every measured value before rounding up (`math.ceil`). Default is `1.10` (10 % headroom).

### Output example (printed summary)

```
Key                                 VRAM    MPS  MPS(c)    Ray  Ray(c)
-----------------------------------------------------------------------
resnet18__cifar10                   228M   894M   1039M   1403M  1869M
```

---

## Simulating layout impact (`registry/sim_layouts.py`)

Before committing new profiles, run the simulator to preview which experiments change their `max_parallel` or `num_workers`.

```bash
source venv/bin/activate
python registry/sim_layouts.py
```

The script compares hardcoded `old_profiles` vs `new_profiles` for all 15 experiments across MPS and Ray, compiled and non-compiled. Output example:

```
Exp   Exec  Comp    K  Old_J Old_W  New_J New_W    dJ
------------------------------------------------------
E01   mps   False   3      3     2      2     2    -1 <--
E06   ray   True   15      5     4      5     4    +0
```

A `<--` flag marks any row where `dJ ≠ 0` (parallel count changed). A `(w±N)` suffix marks worker-count-only changes.

### Updating `sim_layouts.py` with new profiles

When you re-run the profiler and get new numbers:

1. Copy the current content of `new_profiles` dict in `sim_layouts.py` → paste it as `old_profiles`.
2. Fill `new_profiles` with the freshly measured values from `ram_profiles.json`.
3. Re-run `python registry/sim_layouts.py` and review the diff.

> `sim_layouts.py` is a simulation script, not a library. It prints directly and has no imports from the project beyond `math` and `json`. Keep it self-contained.

---

## Interpreting layout changes

| Change | Meaning | Action |
|--------|---------|--------|
| `dJ > 0` | New profile is more conservative → fewer parallel jobs | Check if measurement was noisy; re-run if doubtful |
| `dJ < 0` | New profile allows more parallel jobs | Verify VRAM limit isn't the real bottleneck |
| `dJ = 0, dw ≠ 0` | Same job count, different DataLoader workers | Usually benign |
| All `dJ = 0` | Profiles changed but layouts are stable | Safe to commit |

---

## Workflow: re-profile → validate → commit

```
1. python -m registry.profile_resources          # re-measure
2. Update new_profiles in registry/sim_layouts.py
3. python registry/sim_layouts.py                # review dJ
4. If layouts look reasonable → commit ram_profiles.json + sim_layouts.py
```

---

## Debugging tips

**RAM seems too high after re-profile:**
- Check if another process was running during profiling (noise in MemAvailable).
- Re-run with `--margin 1.0` to see raw numbers, then decide on margin.

**Ray RAM < subprocess RAM (invariant violated before clamping):**
- Expected occasionally due to measurement noise. The profiler clamps it automatically.
- If consistently inverted, Ray init may not be completing before sampling starts.

**`ram_profiles.json` missing `ram_mb_ray` fields:**
- Phase 2 was skipped or failed. Re-run the profiler; Phase 1 completes first so MPS fields are safe.

**`optimize_cluster_layout()` picks fewer workers than expected:**
- Verify the `ram_mb` value passed: for Ray it should be `spec.ram_mb_ray` (or `ram_mb` as fallback), not `spec.ram_mb`.
- Check `RAY_HEAD` and `RAY_WORKER` constants in `sim_layouts.py` match the values in `helpers/hardware.py`.
