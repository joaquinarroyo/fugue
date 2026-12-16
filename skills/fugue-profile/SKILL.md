---
name: fugue-profile
description: Measure and use fugue's RAM/VRAM profiles so parallel runs size their concurrency instead of launching every job at once — `fugue profile` on a GPU, `fugue simulate` to see the layouts a profile set produces, and reading `ram_profiles.json`. Use when a run warns about a missing or incomplete profile, OOMs, uses an unexpected max_parallel, or the user moves to a new GPU or a new (model, dataset) pair.
---

# Profiles: how fugue decides how many jobs fit

Parallel strategies (`mp`, `ray`, `unified_model`) choose how many jobs run at
once and with how many DataLoader workers. In order:

1. what the user sets (`--max-parallel`, `--num-workers`) always wins;
2. otherwise the estimate from the measured profile of the (model, dataset)
   pair, if it is complete for that strategy;
3. otherwise every job at once, with a warning naming the missing fields.

At run time fugue measures only the machine's budget (free VRAM, available RAM,
CPUs) and fills `--vram-safety` / `--ram-safety` of it (default 0.95). Job costs
come only from the profile. `seq` does not use the estimator.

## Where profiles live

`ram_profiles.json` in the profiles dir: `$FUGUE_PROFILES_DIR`, else
`$FUGUE_REGISTRY_DIR`, else `<repo>/registry/` in a clone or
`~/.local/share/fugue/` installed. Nothing ships; a missing file means no
profiles. It is keyed by GPU slug, then by `model__dataset` (lower case):

```json
{"nvidia-l4": {
   "resnet18__cifar10": {"vram_mb": 1450, "ram_mb": 2900, "ram_mb_marginal": 1100, "...": "..."},
   "_host": {"ram_worker_mb": 310, "ram_ray_head_mb": 900}}}
```

A card with no section of its own gets no profiles; it never borrows another
card's numbers.

| Field | Read by | What it is |
|---|---|---|
| `vram_mb` | all parallel | Tensors + allocator per job |
| `vram_process_mb`, `vram_process_compiled_mb` | all parallel | VRAM a process holds outside the allocator (context, modules, cuDNN/cuBLAS; Triton when compiled) |
| `ram_mb`, `ram_mb_marginal` (+ `_compiled`) | `mp` | Host RAM of the first process, then of each extra one |
| `ram_mb_ray`, `ram_mb_ray_marginal`, `ram_mb_ray_compiled` | `ray` | The whole actor (process, Ray worker, job). Compiled is measured with all actors compiling at once |
| `_host.ram_worker_mb` | all parallel | RAM per DataLoader worker |
| `_host.ram_ray_head_mb` | `ray` | Ray's head node, paid once per group |

Every figure includes the `--margin` (default ×1.1). A compiled run reads the
`_compiled` fields.

## Measuring (`fugue profile`, on the GPU host)

```bash
fugue profile                                       # every pair the experiments use
fugue profile --filter resnet18__cifar10            # one pair
fugue profile --model my_net --dataset my_data --batch-size 256   # a pair in no experiment
fugue profile --n 6 --filter resnet18__cifar10      # N processes; use the K you will run for compiled Ray
fugue profile --compile-mode reduce-overhead        # the mode your runs will compile with
fugue profile --output candidate.json               # write elsewhere, to compare first
```

- Runs real training on the GPU: allow minutes per pair, longer compiled.
- Profile the largest batch size you will run: memory is measured at that size.
- It drops the page cache to measure a cold first process, which needs root or
  passwordless `sudo`. Without it the first-process RAM is underestimated
  (`ram_mb_marginal` ≈ `ram_mb` is the sign).
- The file is saved after each phase; a failure keeps what was measured.
- Plugin pairs need the plugin loaded: `FUGUE_PLUGINS=... fugue profile ...`.

## Simulating (`fugue simulate`, anywhere)

Runs each parallel strategy's real planner over the profiles, with no GPU work:

```bash
fugue simulate                                   # layouts today's profiles give on this machine
fugue simulate --against candidate.json          # what a new profile set would change (dJ column)
fugue simulate --card nvidia-t4 --cpus 8 --ram 26500 --vram 15000   # another machine; needed without a GPU
fugue simulate --model resnet18 --dataset cifar10 --k 8             # a pair in no experiment
```

A starred layout is the fallback (incomplete profile: every job at once). A
pair missing from the candidate file prints `---`, not zero.

Workflow for a new card or new pairs:

```text
1. fugue profile --output candidate.json
2. fugue simulate --against candidate.json      # review the change in jobs per layout
3. move candidate.json to the profiles dir as ram_profiles.json
```

## Debugging

| Symptom | Cause / fix |
|---|---|
| "every unit at once" warning | No complete profile for this card and pair; profile it, or set `--max-parallel` |
| OOM despite a profile | Profile measured at a smaller batch, other processes on the GPU, or the mode differs; re-profile, or lower `--vram-safety` |
| Ray workers killed over memory | RAM profile stale or measured without root; re-profile with `sudo` available |
| `max_parallel` changed after re-profiling | Compare the two sets with `fugue simulate --against` |
| Compiled Ray OOMs | Profile with `--n` equal to the run's K: compiling actors peak together |
