# fugue

**fugue** trains many neural networks on a single GPU and measures what you
gain depending on how you run them. You declare a workload — an ensemble, a
cross-validation, a hyperparameter search, a heterogeneous set of models —
choose a concurrency strategy, and fugue writes the time, energy, GPU
utilisation and peak memory of that run to a CSV.

**fugue is extensible by design.** The strategies, workload types, models,
datasets and experiments it ships are a starting set, not a closed list. Each
lives in a registry, and a plugin adds its own from outside through
`fugue.api`, without touching fugue: a model, a dataset, a workload type, or a
whole new concurrency strategy. See [Extending](#extending).

_The name comes from the musical fugue: several independent voices enter on the
same subject and sound at once, each one complete, over a single instrument._

fugue is the experimental tool of an undergraduate thesis (UNR, Licenciatura en
Ciencias de la Computación); the document and its measurements live in the
[thesis repository](https://github.com/joaquinarroyo/thesis), which runs its
campaign through fugue as a plugin (see [Extending](#extending)).

## Why

A lab rarely trains one huge model. It trains **many small ones**: five folds,
ten seeds, twenty hyperparameter configurations. None of them fills the GPU.
Running them one at a time wastes the card; running them all at once sometimes
saturates it and ends up slower. Which one happens depends on the model, the
batch size, the host RAM and the GPU, so you measure it.

fugue helps when you have **one** GPU and many independent trainings. It does
not split **one** large model across GPUs (that is DDP/FSDP).

## Strategies

Every strategy runs the same workload and writes the same metrics. The software
environment (torch, CUDA, driver, CPU) is stored in every result row. These four
ship with fugue; a plugin can add its own (see [Extending](#extending)).

| `--exec` | How it shares the GPU | Where it tends to pay off |
|---|---|---|
| `seq` | One job at a time, in one process | The baseline the speedup is computed against |
| `mp` | One process per job, sharing SMs through CUDA MPS | Medium jobs that do not saturate VRAM |
| `ray` | Ray actors, or Ray Tune trials for HPO; the driver time-slices their contexts | HPO with early stopping |
| `unified_model` | All K models stacked in one process and one CUDA context | Many small jobs, where per-process overhead dominates |

- **`mp`** starts and stops the `nvidia-cuda-mps-control` daemon itself and
  gives each client an even share of SMs. It must be on `PATH` (often in
  `/usr/sbin`). Each process pays its own CUDA context, its own dataset copy
  and, with `--compile`, its own compilation.
- **`ray`** does not use MPS. Its value is the scheduler: `--scheduler fifo`,
  `asha`, `median` or `hyperband`; the last three stop bad trials early.
- **`unified_model`** is an in-house implementation inspired by UnifiedNN
  (Taki et al. 2024), with three switches for ablations, set with
  `--features`: `vf` (one `torch.vmap` kernel for K homogeneous models), `s`
  (one CUDA stream per bucket; off whenever the run compiles) and `fl` (one
  loss over all K). All on by default; `--features vf:0,s:0,fl:0` is the
  paper's configuration. The combination that ran is recorded in the
  `features` column.

## Installation

Python 3.13. Measurements need **Linux with an NVIDIA GPU** (driver ≥ 550; the
CUDA Toolkit is not needed, the wheels ship their own runtime). macOS installs
for development and for reading results. Windows is not supported.

```bash
python3 -m venv venv && source venv/bin/activate
pip install fugue-bench          # the distribution is fugue-bench
fugue --help                     # the command is fugue
```

`fugue` on PyPI is an unrelated project, hence `fugue-bench`; the import name
and the CLI are `fugue`.

pip takes the PyTorch build that PyPI serves, which may not match your driver.
On a machine where the numbers matter, clone and run `setup.sh`: it reads the
driver's CUDA version, picks the matching wheel (cu126, cu129, cu130, or CPU) and
installs fugue in editable mode with the development tools.

```bash
git clone https://github.com/joaquinarroyo/fugue.git && cd fugue
./setup.sh && source venv/bin/activate
```

**Use a virtualenv of its own.** The dependencies are pinned exactly
(`torch==2.13.0`, `ray==2.57.0`): a speedup means something only if every
strategy ran on the same stack, so the stack is part of the instrument. What
you add goes in a plugin (see [Extending](#extending)).

Check:

```bash
nvidia-smi                                                       # driver alive
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
fugue validate                                                   # every experiment resolves
```

## Usage

| Sub-command | What for |
|---|---|
| `fugue run` | Run experiments: one, a range, or a whole matrix |
| `fugue list` | List the experiments with their hyperparameters |
| `fugue validate` | Check a command line, every experiment, and that the models and datasets they name load, without training |
| `fugue profile` | Measure VRAM/RAM per (model, dataset) pair, once per GPU |
| `fugue simulate` | Show the layouts a profile set gives, and what new profiles would change |
| `fugue prefetch` | Download datasets before measuring |

`fugue <command> --help` lists every option. A typical session:

```bash
fugue list
fugue validate --exp demo-ensemble --exec seq mp       # same flags as run; reports every error
fugue prefetch --exp demo-ensemble

fugue run --exp demo-ensemble --exec seq               # baseline
fugue run --exp demo-ensemble --exec mp
fugue run --exp demo-hpo --exec ray --scheduler asha
fugue run --exp demo-ensemble --exec unified_model --compile
```

### Main `fugue run` flags

| Flag | Default | What it does |
|---|---|---|
| `--exp` | — | Experiments: ids as `fugue list` shows them, comma lists, inclusive ranges in that order (`demo-ensemble:demo-cv`, `a:`, `:b`) or `all`. Or describe one ad hoc (below) |
| `--exec` | `seq` | Strategies; several run one cell each |
| `--compile` | `off` | `off`, `on`, or `both` (each cell with and without `torch.compile`) |
| `--compile-mode` | `default` | `reduce-overhead` (CUDA graphs), `max-autotune`, `max-autotune-no-cudagraphs` |
| `--scheduler` | `fifo` | Ray Tune schedulers; an error unless a selected strategy takes one |
| `--features` | each switch's default | A strategy's switches, e.g. `vf:1,s:0,fl:1`; several values run one cell each; an undeclared key is an error |
| `--seed` / `--split-seed` | 42 / 0 | Training seed (job *i* uses seed + *i*) and split seed |
| `--deterministic` | off | Reproducible kernels instead of cudnn benchmark mode; costs speed, recorded in `determinism` |
| `--keep-last-batch` | off | Keep the short last training batch (dropped by default, for every strategy) |
| `--max-parallel` | estimated | Jobs at once (sub-models under `unified_model`) |
| `--num-workers` | estimated | DataLoader workers per job |
| `--vram-safety` / `--ram-safety` | 0.95 | Share of free VRAM / available RAM the estimate may fill |
| `--gpu` | 0 | GPU index |
| `--no-save-results` | off | Run without writing results |

### Ad-hoc runs

No experiment needs to be defined to try something; describe it on the command
line. Defaults: `--type ensemble`, `--k 3`, `--epochs 5`, `--batch-size 128`,
`--lr 0.01`, `--optimizer adamw`, `--task classification`. The run is recorded
as `adhoc` unless you pass `--name`.

```bash
fugue run --model resnet18 --dataset cifar10 --k 5 --epochs 10 --exec mp
fugue run --model mlp --dataset mnist --type cv --k 5 --name mlp-cv
fugue run --model resnet18 --dataset cifar10 --type hpo \
          --search-space lr=0.1,0.01 batch_size=64,128 --exec ray
fugue run --type multi_model --model simplecnn resnet18 --dataset mnist cifar10
```

### Campaigns

`fugue run` takes several values of each selector and runs their product.

```bash
fugue run --exp all --exec seq mp ray unified_model
fugue run --exp demo-ensemble,demo-cv --exec mp --compile both
fugue run --exp demo-hpo --exec ray --scheduler fifo asha
fugue run --exp all --exec unified_model --features vf:0,s:0,fl:0 vf:1,s:0,fl:0 vf:1,s:1,fl:0 vf:1,s:1,fl:1 --passes 3 --resume
```

- `--passes N` repeats the whole matrix.
- `--resume` skips cells already in `master_groups.csv` (counted per pass);
  `--since TIMESTAMP` ignores older rows.
- `--retries N` is the number of attempts per cell (default 1).

Each cell runs in its own process: the TorchInductor cache starts cold, so
compile warmup is measured; the CUDA context and the allocator start clean;
and a hung cell can be killed. A watchdog declares a cell dead when it stops
using CPU **and** GPU.

### Concurrency: estimated, or by hand

For parallel strategies, how many jobs run at once and with how many
DataLoader workers is estimated from a measured VRAM/RAM profile of the
(model, dataset) pair, and recorded in `max_parallel`. **The profile is
optional.** Without one, fugue warns and launches every job together; that may
fit or may OOM. `--max-parallel` fixes the group size by hand:

```bash
fugue run --exp demo-ensemble --exec mp                    # all 4 at once
fugue run --exp demo-ensemble --exec mp --max-parallel 2   # two at a time
```

`fugue profile` measures the pair on the current GPU (minutes per pair; needs
root or passwordless sudo for a cold-cache measurement), and `fugue simulate`
shows what layouts the profiles give, with no GPU work.

### Configuration through the environment

Every variable has a working default. Defaults differ between a clone and a
pip install, so an installed fugue never writes inside `site-packages`.

| Variable | Clone | pip install | What for |
|---|---|---|---|
| `FUGUE_DATA_DIR` | `<repo>/data` | `~/.cache/fugue/data` | Datasets |
| `FUGUE_RUNS_DIR` | `<repo>/runs` | `./runs` | Result CSVs |
| `FUGUE_REGISTRY_DIR` | `<repo>/registry` | `~/.local/share/fugue` | Your `experiments.json` and measured `ram_profiles.json` |
| `FUGUE_EXPERIMENTS_DIR` | registry dir | registry dir | Only `experiments.json` |
| `FUGUE_PROFILES_DIR` | registry dir | registry dir | Only `ram_profiles.json` |
| `FUGUE_OFFLINE` | unset | unset | Truthy: never download; loaders fail naming the path expected |
| `FUGUE_PLUGINS` | unset | unset | Comma-separated modules or `.py` files to load: models, datasets, experiments, workloads, strategies, … |

## What it produces

A result is **one row**, not a directory:

```
runs/
├── master_groups.csv       # one row per group: makespan, energy, peak VRAM, environment
├── master_individual.csv   # one row per job: time, throughput, energy, final accuracy
└── samples/                # optional GPU time series
```

The most-used columns: `executor`, `compile`, `exp_id`, `T_group` (group
makespan), `throughput_group`, `energy_group`, `vram_peak_mb`,
`max_parallel`. Speedup is not stored; it is `seq`'s `T_group` over the other
strategy's. Every column is described in
[columns.md](https://github.com/joaquinarroyo/fugue/blob/main/skills/fugue-results/references/columns.md).

fugue measures and writes CSVs; it does not draw figures.

## Experiments

Three small demos ship with the tool, one per workload the built-in models
(`mlp`, `simplecnn`, `resnet18`, `resnet50`) and datasets (`mnist`, `cifar10`,
`cifar100`) can run:

| ID | Type | What it parallelises | K |
|---|---|---|---|
| `demo-ensemble` | `ensemble` | Four ResNet18 on CIFAR-10, different seeds | 4 |
| `demo-cv` | `cv` | 3-fold cross-validation of a small CNN on MNIST | 3 |
| `demo-hpo` | `hpo` | A 2×2 grid over learning rate and batch size | 4 |

To keep an experiment, write it in `experiments.json` in the registry dir, or
register it from a plugin.

## Extending

Everything fugue knows lives in a registry: models, datasets, experiments,
workload types, strategies, tasks, optimizers, splits. A plugin registers into
them from outside and imports only `fugue.api`. Re-registering a name, a
built-in included, raises. Load a plugin with `$FUGUE_PLUGINS` or, from an
installed package, the `fugue.plugins` entry point:

```toml
[project.entry-points."fugue.plugins"]
my_lab = "my_lab.fugue_plugin"
```

```python
# my_lab/fugue_plugin.py
from fugue.api import Download, register_dataset, register_experiment, register_model

@register_model("my_net")
def build(n_classes, in_shape):
    ...                                   # -> nn.Module

@register_dataset("my_data", downloads=(  # downloads is optional, verified by MD5
    Download("my_data.tar.gz", md5="...", urls=("https://mirror/a",)),
))
def load(root, download):
    ...                                   # -> DatasetBundle(train, test, n_classes, in_shape)

register_experiment("my-ensemble", {
    "type": "ensemble", "model": "my_net", "dataset": "my_data",
    "committee_size": 4, "batch_size": 128, "epochs": 5, "lr": 0.01,
    "record": {"size": "small"},          # optional extra columns in the group row
})
```

```bash
FUGUE_PLUGINS=my_lab.fugue_plugin fugue validate
```

A **strategy** is one `Strategy` subclass: its declaration (slug, switches,
columns) in class attributes, and how a group's units run in `execute()`. fugue
does the rest in one fixed sequence: `start()`, the layout, the group's clock,
`execute()`, `stop()`, the group row. Its `Trainer` trains a `Unit` (the jobs
one step loop trains together), inherits every training step and may override
one only with the reason written in `reasons`. A **workload type**, **task**,
**optimizer** and **split** are registered the same way.

[`examples/plugin.py`](examples/plugin.py) is a complete plugin — a model, a
synthetic dataset, a workload and a strategy — that runs on CPU (needs a
clone; see [`examples/README.md`](examples/README.md)). The `fugue-plugin`
skill below documents every registration.

## Using fugue with an agent

The repository ships [Agent Skills](https://agentskills.io) that teach a
coding agent (Claude Code, Codex, Cursor, …) to use fugue:

| Skill | For |
|---|---|
| `fugue-run` | Installing, running experiments and matrices, debugging a run |
| `fugue-plugin` | Registering models, datasets, experiments and strategies |
| `fugue-results` | Reading the CSVs: speedup, energy, VRAM, every column |
| `fugue-profile` | Profiles, `fugue profile` and `fugue simulate` |

```bash
npx skills add joaquinarroyo/fugue                        # all four, into this project
npx skills add joaquinarroyo/fugue --skill fugue-results  # only one
npx skills add joaquinarroyo/fugue -g                     # for every project
```

## Common problems

**`nvidia-smi` fails after a kernel update.** DKMS did not rebuild the NVIDIA
module for the new kernel (`dkms status` shows which ones exist):

```bash
sudo apt-get install -y linux-headers-$(uname -r)
sudo dkms install <module>/<version> -k $(uname -r) && sudo modprobe nvidia   # as dkms status names it
```

**MPS does not start, or a daemon is left over** from a killed run:

```bash
sudo pkill -f nvidia-cuda-mps && sudo rm -rf /tmp/mps_pipe /tmp/mps_log
```

**Out of memory, or Ray kills workers over memory.** The pair has no profile
for this GPU, or it is stale. Lower `--max-parallel`, or measure with
`fugue profile` and compare with `fugue simulate --against`.

**`torch.compile` fails.** On `ptxas` or Triton errors, reinstall torch from
its official wheel, which ships `ptxas`. On `nvcc` or `cpp_extension` errors,
install the CUDA Toolkit.

## Development

Architecture, conventions, CI and releasing are in [AGENTS.md](AGENTS.md).

## License

MIT — see [LICENSE](LICENSE).
