---
name: fugue-run
description: Install fugue and run GPU concurrency benchmarks with it — one experiment, an ad-hoc run, or a whole matrix of strategies (seq, mp, ray, unified_model), with resume and retries. Use when the user wants to benchmark training many small models on one GPU, run `fugue run`/`fugue validate`/`fugue list`, pick a strategy, sweep `--features` or `--compile`, or debug a run that failed or wrote no row.
---

# Running fugue

fugue trains many small models on **one** NVIDIA GPU and measures each way of
sharing it. Every run appends rows to two CSVs; nothing else is the result.

## Install

```bash
python3 -m venv venv && source venv/bin/activate
pip install fugue-bench        # the distribution; the command is `fugue`
fugue --help
```

pip takes PyTorch from PyPI, which may not match the GPU driver. Where the
numbers matter, clone and let the script pick the wheel from the driver:

```bash
git clone https://github.com/joaquinarroyo/fugue.git && cd fugue
./setup.sh                     # creates venv/, cu126, cu129, cu130 or CPU torch
source venv/bin/activate
```

Python 3.13 only. Linux + NVIDIA driver ≥ 550 for measurements; macOS installs
for development but cannot measure. Use a virtualenv of its own: the
dependencies are pinned exactly (the stack is part of the measurement).

## Before a run

```bash
fugue list                       # experiments, with their hyperparameters
fugue validate --exp demo-ensemble --exec mp ray   # every input checked, nothing runs
fugue prefetch --exp demo-ensemble                 # download datasets outside the clock
```

`fugue validate` takes the same flags as `fugue run` and reports every error at
once (unknown id, a `--features` key no selected strategy declares,
`--scheduler` with no strategy that takes one), then checks every experiment
definition. Exit code 2 when the command line is wrong, 1 when an experiment
is broken (a missing key; a model or dataset that is not registered, does not
import or takes other arguments), 0 otherwise.

## Strategies (`--exec`)

| Slug | How it shares the GPU | Needs |
|---|---|---|
| `seq` | One job after another (the baseline) | — |
| `mp` | One process per job, sharing SMs through CUDA MPS | `nvidia-cuda-mps-control` on `PATH` |
| `ray` | Ray actors, or Ray Tune trials for HPO (`--scheduler fifo asha median hyperband`) | — |
| `unified_model` | All K models stacked in one process and one CUDA context | — |

`unified_model` switches: `--features vf:1,s:1,fl:1` (vmap forward, CUDA
streams per bucket, fused loss). All on by default; keys left out keep their
default. Streams are off whenever the run compiles.

## Running

```bash
# One experiment
fugue run --exp demo-ensemble --exec mp
fugue run --exp demo-hpo --exec ray --scheduler asha

# Ad hoc, no experiment defined (defaults: --type ensemble --k 3 --epochs 5
# --batch-size 128 --lr 0.01 --optimizer adamw; recorded as exp_id `adhoc`)
fugue run --model resnet18 --dataset cifar10 --k 5 --epochs 10 --exec mp
fugue run --model mlp --dataset mnist --type cv --k 5 --name mlp-cv
fugue run --model resnet18 --dataset cifar10 --type hpo --search-space lr=0.1,0.01 batch_size=64,128 --exec ray

# A matrix: the product of every multi-valued flag, one subprocess per cell
fugue run --exp all --exec seq mp ray unified_model
fugue run --exp demo-ensemble:demo-hpo --exec unified_model --features vf:0,s:0,fl:0 vf:1,s:0,fl:0 --passes 3 --resume
fugue run --exp demo-hpo --exec ray --scheduler fifo asha --compile both
```

Selection: ids as `fugue list` prints them, comma lists, inclusive ranges in
that order (`a:b`, `a:`, `:b`), or `all`.

| Flag | Default | Effect |
|---|---|---|
| `--compile off\|on\|both` | off | `torch.compile`; `both` runs each cell twice |
| `--compile-mode` | `default` | `reduce-overhead` for CUDA graphs, `max-autotune`, … |
| `--max-parallel N` | estimated | Jobs at once (sub-models for `unified_model`) |
| `--num-workers N` | estimated | DataLoader workers per job |
| `--vram-safety F` / `--ram-safety F` | 0.95 | Share of free VRAM / RAM the estimate may fill |
| `--seed` / `--split-seed` | 42 / 0 | Each job adds its index to `--seed` |
| `--deterministic` | off | Reproducible kernels instead of cudnn benchmark (costs speed) |
| `--keep-last-batch` | off | Keep the short last batch (dropped by default) |
| `--passes N` | 1 | Repeat the whole matrix |
| `--resume` | off | Skip cells already in `master_groups.csv`, per pass |
| `--since TS` | — | With `--resume`, only rows at or after `TS` count |
| `--retries N` | 1 | Attempts per cell |
| `--no-save-results` | off | Write nothing |
| `--gpu N` | 0 | GPU index |

Each cell is a fresh process: cold Inductor cache, clean CUDA context. A
watchdog kills a cell that stops using CPU **and** GPU.

**Concurrency.** Without a measured profile for the (model, dataset) pair,
parallel strategies launch every job at once, with a warning. If that OOMs,
cap it with `--max-parallel`, or measure a profile (skill `fugue-profile`).

## Where results go

`runs/master_groups.csv` (one row per group) and `runs/master_individual.csv`
(one row per job), plus optional `runs/samples/`. A clone writes under the
repo; a pip install writes `./runs` in the working directory. Reading them:
skill `fugue-results`.

## Environment

| Variable | Default (clone / pip) | Purpose |
|---|---|---|
| `FUGUE_DATA_DIR` | `<repo>/data` / `~/.cache/fugue/data` | Datasets |
| `FUGUE_RUNS_DIR` | `<repo>/runs` / `./runs` | Result CSVs |
| `FUGUE_REGISTRY_DIR` | `<repo>/registry` / `~/.local/share/fugue` | Your `experiments.json` and measured `ram_profiles.json` |
| `FUGUE_EXPERIMENTS_DIR`, `FUGUE_PROFILES_DIR` | the registry dir | Split the two files |
| `FUGUE_OFFLINE` | unset | Truthy: never download |
| `FUGUE_PLUGINS` | unset | Modules or `.py` files to load (skill `fugue-plugin`) |

## When a run fails

| Symptom | Fix |
|---|---|
| CUDA OOM | `--max-parallel` lower, a smaller `batch_size`, or profile the pair |
| No row in the CSV | The group died before writing; rerun with `--resume` (rows are appended only when a group finishes) |
| Ray error with no detail | Capture the console: `fugue run ... 2>&1 \| tee ray.log` |
| MPS daemon left running | `nvidia-cuda-mps-control -d quit`, or `sudo pkill -f nvidia-cuda-mps && sudo rm -rf /tmp/mps_pipe /tmp/mps_log` |
| `nvidia-smi` fails after a kernel update | Rebuild the module `dkms status` names: `sudo dkms install <module>/<version> -k $(uname -r)`, then `sudo modprobe nvidia` |
| `torch.compile` fails on `ptxas`/Triton | Reinstall the official torch wheel (it ships `ptxas`) |
| Validation error, exit 2 or 1 | Read the list it prints: 2 is the command line, 1 an experiment definition; every error is reported together |
