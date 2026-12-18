"""A complete plugin: a model, a dataset, a workload and a strategy.

Nothing here edits fugue. Everything is registered from outside, the way code
in your own repository would do it, and every name it imports comes from
``fugue.api``, the documented extension surface.

The case: a lab wants to measure a concurrency strategy fugue does not ship —
N threads in one process, each job on its own CUDA stream — over a workload it
does not ship either: a *learning curve*, the same model trained on growing
fractions of the training set.

Run it::

    export FUGUE_PLUGINS=examples/plugin.py
    export FUGUE_EXPERIMENTS_DIR=examples          # X01 lives in examples/experiments.json
    fugue list                                     # X01 is there
    fugue validate                                 # its model, dataset and type resolve
    fugue run --exp X01 --exec threads seq --no-save-results

The dataset is synthetic, so this runs anywhere — no download, no GPU. What it
proves is the wiring, not a benchmark result: threads under the GIL on a CPU
says nothing about threads over CUDA streams on a card.

``tests/test_example_plugin.py`` runs exactly that, which is what keeps this
file honest when the extension surface changes.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from fugue.api import (
    Callback,
    DatasetBundle,
    Features,
    Flag,
    JobSpec,
    RunContext,
    RunOptions,
    SplitSpec,
    Strategy,
    Trainer,
    Unit,
    UnitOptions,
    WorkloadStrategy,
    register_dataset,
    register_model,
    register_strategy,
    register_workload,
)

# ── A model and a dataset ────────────────────────────────────────────────────
# Both are name -> factory. The model gets the shape of the data and returns a
# bare module; the dataset gets a storage root and whether it may download.


@register_model("lab_mlp")
def build_lab_mlp(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    n_in = 1
    for dim in in_shape:
        n_in *= dim
    return nn.Sequential(
        nn.Flatten(), nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, n_classes)
    )


@register_dataset("lab_blobs")
def load_lab_blobs(root: Path, download: bool) -> DatasetBundle:
    """Synthetic and deterministic, so it never touches the network.

    ``download`` is ignored for the same reason: there is nothing to fetch, and
    an offline run of this dataset has to behave exactly like an online one.
    """
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2048, 16, generator=generator)
    y = (x[:, 0] > 0).long()
    cut = 1536
    return DatasetBundle(
        train=TensorDataset(x[:cut], y[:cut]),
        test=TensorDataset(x[cut:], y[cut:]),
        n_classes=2,
        in_shape=(16,),
    )


# ── A workload: the learning curve ───────────────────────────────────────────


@register_workload("learning_curve")
class LearningCurveWorkload(WorkloadStrategy):
    """One job per training-set fraction, run as one concurrent group.

    Note what distinguishes the jobs: not the model or the split *kind*, but
    how much of the training side each one uses. ``train_frac`` is a dimension
    of every split rather than a kind of its own, so a learning curve composes
    with a fixed split, a holdout or each fold of a k-fold.
    """

    required_keys = ("fractions",)

    #: Without this the fraction each job trained on would survive only inside
    #: its job_id, as text. Declared here, it becomes a column of
    #: master_individual.csv and the curve is one groupby away.
    records = ("train_fraction",)

    @classmethod
    def job_count(cls, cfg: dict[str, Any]) -> int:
        return len(cfg.get("fractions", ()))

    @classmethod
    def adhoc_config(cls, common: dict[str, Any], args: Any) -> dict[str, Any]:
        """What ``fugue run --type learning_curve --k N`` means."""
        return {**common, "fractions": [0.25, 0.5, 0.75, 1.0][: args.k]}

    def generate_jobs(self, exp_id: str, **kwargs) -> list[JobSpec]:
        cfg = self.config(exp_id)
        compile_mode: bool = kwargs.get("compile", False)
        return [
            self._make_job(
                exp_id=exp_id,
                job_id=f"{exp_id}_lc{int(frac * 100)}",
                split=SplitSpec(kind="fixed", train_frac=frac, seed=0),
                compile=compile_mode,
                extra={"train_fraction": frac},
            )
            for frac in cfg["fractions"]
        ]


# ── The strategy: one class, and a trainer ───────────────────────────────────
# The strategy declares itself in class attributes and says how a group's units
# run in `execute` — here, over threads of this process. fugue does the rest:
# the layout, the group's clock and device monitor, the group row. The trainer
# trains each unit; it inherits every step of the common path, so a job trains
# here exactly as it does under the baseline.


class EpochTimes(Callback):
    """A measurement of the plugin's own: each job's slowest and fastest epoch.

    A callback answers the events it needs — training begins and ends once,
    each epoch begins and ends — and the trainer sends them; nothing calls it
    by hand. Its columns reach the job's row through ``fields``.
    """

    def on_train_begin(self, trainer, state):
        self.times: list[float] = []

    def on_epoch_begin(self, trainer, state, epoch):
        self.t0 = perf_counter()

    def on_epoch_end(self, trainer, state, epoch):
        self.times.append(perf_counter() - self.t0)

    def on_train_end(self, trainer, state):
        self.slowest, self.fastest = max(self.times), min(self.times)

    def fields(self):
        return {"epoch_slowest_s": self.slowest, "epoch_fastest_s": self.fastest}


class ThreadsTrainer(Trainer):
    """Overrides no step: what differs is where jobs run, not how. It adds a
    callback, the same way a trainer adds any measurement of its own."""

    def __init__(
        self, opts: UnitOptions | None = None, callbacks: Sequence[Callback] = ()
    ) -> None:
        super().__init__(opts, [EpochTimes(), *callbacks])


# Its columns — the feature signature for the group, which slot ran each job —
# appear in the two CSV headers because they are declared here; nothing in
# fugue is edited for it.
@register_strategy
class Threads(Strategy):
    """Run a group's units in N threads of a single process."""

    slug = "threads"
    label = "Threads"
    trainer = ThreadsTrainer
    # Group columns: one recorded while running, one derived from the jobs'
    # rows in `aggregate`.
    records = ("features", "slowest_epoch_s")
    # Per-job columns: one set in `execute`, two from the EpochTimes callback.
    records_job = ("thread_slot", "epoch_slowest_s", "epoch_fastest_s")
    # Its own switch, asked for as `--features ts:0`. The parser, the child
    # argv, the recorded signature and the resume check all read this.
    features = (
        Flag("ts", "thread streams", help="give each thread its own CUDA stream"),
    )

    def __init__(self, *, features: Features | None = None, **limits: Any) -> None:
        super().__init__(**limits)
        # The run's switches as the declaration settled them: defaults filled
        # in, read with `enabled`.
        self.switches = features or Threads.effective(RunOptions())

    def execute(self, units: list[Unit], run: RunContext) -> list[dict[str, Any]]:
        # How many at once was planned before the clock started: a complete
        # measured profile decides it; --max-parallel always wins; with
        # neither, everything runs at once and says what is missing.
        # A group column known while running goes through `run.record`.
        run.record(features=self.switches.csv())

        def train(slot: int, unit: Unit) -> dict[str, Any]:
            stream = (
                torch.cuda.Stream()
                if self.switches.enabled("ts") and torch.cuda.is_available()
                else None
            )
            with torch.cuda.stream(stream) if stream else nullcontext():
                # Trained in this thread with the strategy's trainer. The jobs
                # overlap, so the device is monitored once, for the group.
                [row] = run.here(unit)
            # A per-job column of this strategy's own: which slot ran it.
            row["thread_slot"] = slot
            return row

        with ThreadPoolExecutor(max_workers=max(1, run.layout.units)) as pool:
            return list(pool.map(train, range(len(units)), units))

    def aggregate(self, results: list[dict[str, Any]], **group: Any) -> dict[str, Any]:
        # A group column derived from the jobs' rows: the standard row, extended.
        row = super().aggregate(results, **group)
        row["slowest_epoch_s"] = max(r["epoch_slowest_s"] for r in results)
        return row

    # The group's steady memory is the largest job's by default (`group_vram`),
    # right for threads of one process; a strategy with a process per job
    # overrides it with the sum.
