# runs/ — the thesis's measurements

**These are not a general benchmark suite.** They are the campaign behind one
undergraduate thesis: 540 groups over 17 experiments, measured between 4 August and 8
September 2026 on two specific GPUs, plus three re-measurements in November: on the 24th,
on the 24th–25th, and on the 28th–29th (below). Read them as *this* thesis's evidence, not as
reference numbers for your hardware.

They are versioned on purpose. The figures and tables of the document are
derived from them, so keeping them here means the thesis can be re-rendered
without a GPU and without re-running a campaign that takes days.

| | |
| --- | --- |
| Groups | 540 (`master_groups.csv`) |
| Individual jobs | 3312 (`master_individual.csv`) |
| Experiments | 17 (E01–E17) |
| Executors | `seq`, `mp`, `ray`, `unified_model` |
| GPUs | Tesla T4 (16 GB) and NVIDIA L4 (24 GB), on GCP |
| Measured | 2026-08-04 to 2026-09-08, 2026-11-24 to 2026-11-25, and 2026-11-28 to 2026-11-29 (see below) |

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

## The re-measured rows

The 24 Unified Model groups of the HPO experiments on the T4 (E12–E15, with and
without compilation, three passes; 174 jobs) were measured again on 2026-11-24
with `be322fc6`, and replaced the August rows in place. In August the shared
DataLoader was unreachable in HPO, so K trials over one partition opened K
loaders, each with its own worker floor; `40b888b1` fixed it. The rest of the
campaign was not re-run: no other fix in that commit changes `T_group` for
`seq`, `mp` or `ray`.

Same machine class and environment as August (n1-standard-8, Skylake @ 2.00 GHz,
T4, driver 610.57.04, torch 2.11.0+cu130), checked with a calibration run of
`seq` and `mp` on E12 that landed within 3% of the August means. Two
differences against the rows beside them: `total_samples` counts the dropped
tail batch (the loader always dropped it; the column now says so), and the
BatchNorm change in `7f41f8f8` is in, which costs the Unified Model on models
with BatchNorm.

The Unified Model ablation on the L4 (E01, E06, E12, E15, E16 and E17, six
configurations each) was also run again, on 2026-11-24 and 25 with `be322fc6`,
three passes instead of two: 108 groups and 702 jobs that replace the 72 August
groups. In August the compiled cells of E01, E06, E16 and E17 ran eager — the
shared-loader buckets call `forward` and the tool compiled `forward_per_sub`,
fixed in `aecea9ba` — and the rest of the ablation predates `40b888b1` and
`7f41f8f8`, so the whole ablation was repeated with one version of the tool
rather than patching four cells. Same machine class and environment as August
(g2-standard-8, L4, driver 610.57.04, torch 2.11.0+cu130). The standard deviation
between passes stays under 2% of the cell mean.

One correction does not come from a new run. In August, the Unified Model's
cross-validation buckets gave each fold its own loader with `drop_last=True`,
so every epoch trained ⌊N/B⌋·B samples, but `total_samples` recorded N per
epoch (fixed for later runs in `40b888b1`). Only E07 and E08 are affected,
where B does not divide the fold size: their 12 groups and 36 jobs now carry
the samples actually trained (499 200 per group instead of 500 000), and their
throughputs are recomputed from the same measured times. No time, energy,
memory or utilisation value changes.

### The compiled `seq`, `mp` and `ray` rows (2026-11-28 and 29)

In August the unified model compiled with `mode="reduce-overhead"` and the other
three strategies with the default mode, so every compiled comparison between
strategies also compared two compile modes. Nothing in the standard training
loop required that. The 171 compiled groups of `seq`, `mp` and `ray` on the T4
(E01–E15, three passes, 1044 jobs) were measured again with
`--compile-mode reduce-overhead` (`e908cf07`, PR #51) and replaced the August
rows; the uncompiled rows are untouched.

Three VMs with a T4, Broadwell @ 2.20 GHz (the clock the September rows already
have), 8 vCPU and 30 GB (n1-standard-8; the third an n1-custom-8-30720, the same
resources), driver 610.57.04, torch 2.11.0+cu130, Ray 2.53.0. Each calibrated
against August on E12 uncompiled. `seq` comes from the first (+0.6 %), `ray` from
the second (`seq` +0.4 %, `mp` −0.0 %). The first also ran `mp`, but its `mp`
calibrated 3.9 % faster than August, and its compiled `mp` came out 3–10 % faster
than the same cells on another VM, in every experiment: a bias in favour of
compiling. Those 45 groups were dropped and `mp` was measured again on the third
VM on the 29th (`mp` +0.4 % over three E12 runs, `seq` −1.9 %).

To see whether a VM that matches August on E12 matches it elsewhere, the third
also ran uncompiled `mp` once on each of E01–E15 with August's layouts: 7 of the
15 fall within ±3 % of August, the rest between −8.6 % (E10) and +9.9 % (E02),
median −1.0 %. The cause was not isolated (machine or code). It has no direction,
so it does not tilt compiled against uncompiled; it does bound how small a
per-experiment difference these rows can resolve. Taking `mp`'s uncompiled
baseline from the same VM moves its compile break-even from 817 s to 844 s.

The layout was not estimated: every cell ran its K jobs at once
(`--max-parallel K`) with August's DataLoader workers. The one difference is
compiled `ray` on E06, which August's estimator, at its RAM limit, ran with 13,
15 and 14 actors in its three passes; it runs all 15 here, as its uncompiled
rows do.

`--resume` did not count `ray` rows outside HPO, which carry no scheduler
(fixed in `a644981f`), so campaign B ran E01–E11 six times instead of three.
The first group of each pass was kept, one per pass like every other cell; the
33 extra groups and 174 jobs are not here.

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
