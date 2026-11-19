# runs/ — the thesis's measurements

**These are not a general benchmark suite.** They are the campaign behind one
undergraduate thesis: 504 groups over 17 experiments, measured between 4 August and 8
September 2026 on two specific GPUs. Read them as *this* thesis's evidence, not as
reference numbers for your hardware.

They are versioned on purpose. The figures and tables of the document are
derived from them, so keeping them here means the thesis can be re-rendered
without a GPU and without re-running a campaign that takes days.

| | |
| --- | --- |
| Groups | 504 (`master_groups.csv`) |
| Individual jobs | 3078 (`master_individual.csv`) |
| Experiments | 17 (E01–E17) |
| Executors | `seq`, `mp`, `ray`, `unified_model` |
| GPUs | Tesla T4 (16 GB) and NVIDIA L4 (24 GB), on GCP |
| Measured | 2026-08-04 to 2026-09-08 |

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

## Regenerating the figures from them

```bash
fugue plots               # every figure and table the CSVs support
fugue plots --lang en     # same, with English labels
```

The renders land under `figs/<timestamp>/` and are **not** versioned: they are
derived, and the ones the document uses are copied by hand into the
[thesis](https://github.com/joaquinarroyo/thesis) repo.
