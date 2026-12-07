# runs/ — the thesis's measurements

**These are not a general benchmark suite.** They are the campaign behind one
undergraduate thesis: 540 groups over 17 experiments, measured from 3 to 5 December
2026 on two specific GPUs. Read them as *this* thesis's evidence, not as
reference numbers for your hardware.

They are versioned on purpose. The figures and tables of the document are
derived from them, so keeping them here means the thesis can be re-rendered
without a GPU and without re-running a campaign that takes days.

| | |
| --- | --- |
| Groups | 540 (`master_groups.csv`): 432 on the T4, 108 on the L4 |
| Individual jobs | 3312 (`master_individual.csv`) |
| Experiments | 17 (E01–E17) |
| Executors | `seq`, `mp`, `ray`, `unified_model` |
| GPUs | Tesla T4 (16 GB) and NVIDIA L4 (24 GB), on GCP |
| Measured | 2026-12-03 to 2026-12-05 |
| Tool | `5d83141d` (PR #63), the same for every row |

## The two files

**`master_groups.csv`** — one row per *group*: a whole workload run by one
executor under one configuration. This is what the comparisons are built on,
because the thing being compared is how long the whole set takes, not any
single job.

**`master_individual.csv`** — one row per *job* inside those groups. Used for
the distributions and for the accuracy-parity check.

Every row carries the environment it was measured in — `gpu_name`,
`torch_version`, `cuda_version`, `nv_driver_version`, `cpu_model`, `cpu_cores`
— next to the numbers it qualifies. That is not redundancy: a speedup measured
on a T4 under one torch version is not comparable to one measured on an L4
under another, and without those columns the rows would silently look
comparable.

`compile_mode` says which `torch.compile` mode a compiled row ran in, and is
blank for a row that did not compile. Every compiled row here is
`reduce-overhead`: the unified model always compiled that way, and the
compiled `seq`, `mp` and `ray` rows were measured again in it (below). The
columns a later version of the tool added — `compile_mode`, `head_overhead_mb`
and `gpu_compute_mode` in the groups file, `compile_mode`, `split_id` and
`train_frac` in the jobs file — are blank in the rows measured before them,
except for `compile_mode`, filled in where the mode is known.

## How they were measured

Every row comes from one run of the final tool (`5d83141d`), started from scratch
on two fresh VMs, one per series, so that no comparison mixes machines or versions:

- **T4** — the main series: E01–E15, `seq`, `mp`, `ray` and `unified_model`, with
  and without `torch.compile` (every compiled row in `reduce-overhead`), three
  passes. n1-standard-8 (8 vCPU, Xeon @ 2.00 GHz, 30 GB) in `europe-west4-c`.
  2026-12-03 06:20 to 2026-12-05 06:07 UTC.
- **L4** — the Unified Model ablation: E01, E06, E12, E15, E16 and E17, six
  configurations each, three passes. g2-standard-8 (8 vCPU, Xeon @ 2.20 GHz,
  32 GB) in `europe-west6-b`. 2026-12-03 06:22 to 2026-12-04 15:40 UTC.

Both: Ubuntu 22.04, driver 610.57.04, Python 3.13.15, torch 2.11.0+cu130,
Ray 2.53.0, datasets fetched before the first run. Passes outside, cells inside;
every cell runs its K jobs at once (`--max-parallel K`) with the DataLoader
workers of the earlier campaigns, and the Unified Model's cross-validation cells
take theirs from the per-loader rule.

No cell failed. Between passes the standard deviation of `T_group` stays under
4 % of the cell mean, except for `ray` with ASHA or HyperBand, whose pruning
decides how much each pass trains (up to 22 %).

### `vram_steady_mb`, written on 5 December

The campaign recorded `vram_steady_mb` as what PyTorch's allocator reserved
after the first epoch. That left out what each process holds outside the
allocator -- its CUDA context, the kernels loaded into it, the libraries'
handles -- which is paid once per process and is what separates one process per
job from one process for the group. The tool now measures it (PR #67); these
rows were not re-run, and the column was rewritten from measurements on the same
two VMs and versions:

- `seq`, `mp`, `ray`: each job's reserved peak from the campaign, plus what one
  process of that experiment, compile slice and K holds outside the allocator,
  read from NVML with K processes alive after 30 training steps. Under MPS, the
  server (28 MiB on the T4) is added once per group, and a client holds less the
  larger K is, since each gets 100/K % of the SMs. On the T4 a process alone
  holds 136-148 MiB (156-176 compiled), an MPS client 48-102 (68-130).
- `unified_model`: the group's value from a 2-epoch run of the same
  configuration with PR #67, on the T4 for E01-E15 and on the L4 for the
  ablation. Its excess over the campaign's reserved peak (136-190 MiB on the T4,
  148 for the ResNet ensembles, as the probe measured for one process) is what
  checks that the allocator reserves now what it reserved then.
- The groups of a pruning scheduler sum the trials that went past their first
  epoch; a trial stopped at the first one has no steady figure and no longer
  holds memory.

Only that column changed. The measurements and the scripts are kept with the
thesis's working notes (`docs/feedback/13-11-2026/`).

## Reading them

Speedup is **not** stored. It is derived when plotting, as the `T_group` of
`seq` over the `T_group` of the strategy being compared, within the same
experiment and the same `compile` setting. Deriving it rather than storing it
is what stops a stale speedup surviving a correction to the underlying time.

The columns most used downstream: `executor`, `compile`, `exp_id`, `T_group`
(the group's makespan), `throughput_group`, `energy_group`, `vram_peak_mb`,
`max_parallel`. `features` records which Unified Model extensions were on for
that row (`vf:1,s:1,fl:0` = vectorised forward and streams on, fused loss off).

The full schema of both files is in [AGENTS.md](../AGENTS.md).

## They do not ship with the package

`runs/` is excluded from the distribution. `pip install fugue-bench` gets the
tool, not one person's measurements — and a fresh install writes its own runs
to the working directory, never here. Someone reproducing the thesis clones the
repo; someone benchmarking their own hardware does not want these rows in the
way.

## The figures drawn from them

The [thesis](https://github.com/joaquinarroyo/thesis) repository generates its
figures and tables from these files and `registry/ram_profiles.json`, with its
own `gen` command, and reads them from a checkout of this repository beside it. It does not import fugue:
what these rows mean beyond their columns is written down there.
