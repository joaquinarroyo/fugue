"""A complete plugin: a model, a dataset, a workload and a strategy.

Nothing here edits fugue. Everything is registered from outside, the way code
in your own repository would do it, and every name imported below is part of
the documented extension surface.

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

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from fugue.core.workloads import WorkloadStrategy, register_workload
from fugue.helpers.hardware import GPUMonitor
from fugue.helpers.registries import DatasetBundle, register_dataset, register_model
from fugue.helpers.safety import DEFAULT_SAFETY
from fugue.helpers.splitting import SplitSpec
from fugue.strategies.base import Dispatcher
from fugue.strategies.catalog import Strategy, register_strategy
from fugue.strategies.features import Feature, FeatureSet, Rung, Sweep
from fugue.training.trainer import JobSpec, Trainer, Unit, UnitOptions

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
        from fugue.helpers.registries import Registries

        cfg = Registries.RUNS[exp_id]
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


# ── What the executor lets you turn on ───────────────────────────────────────
# Declared once. `fugue run` builds the flags from it, the campaign reproduces
# them in a child process, and the recorded signature comes from the same
# declaration, so a --resume cannot match a row the run would not write.


@dataclass(frozen=True)
class ThreadFeatures:
    streams: bool = True


FEATURES = FeatureSet(
    features=(
        Feature(
            name="streams",
            flag="--enable-thread-streams",
            key="ts",
            help="give each thread its own CUDA stream (default: on)",
        ),
    ),
    baseline_flag="--threads-baseline",
    baseline_help="one shared stream: the naive threading baseline",
    sweeps=(
        Sweep(
            name="thread_ladder",
            help="the two threading configs, one run each",
            rungs=(
                Rung("A: shared stream", False, ()),
                Rung("B: per-thread streams", False, ("streams",)),
            ),
        ),
    ),
    build_target=ThreadFeatures,
)


# ── The strategy: a dispatcher and a trainer ─────────────────────────────────
# The dispatcher decides how a group's jobs are spread — here, over threads of
# this process. The trainer trains each one; it inherits every step of the
# common path, so a job trains here exactly as it does under the baseline.


class ThreadsTrainer(Trainer):
    """Overrides no step: what differs is where jobs run, not how."""


class ThreadsDispatcher(Dispatcher):
    """Run a group's jobs in N threads of a single process."""

    def __init__(
        self,
        *,
        features: ThreadFeatures | None = None,
        max_parallel: int | None = None,
        num_workers: int | None = None,
        vram_safety: float = DEFAULT_SAFETY,
        ram_safety: float = DEFAULT_SAFETY,
    ) -> None:
        super().__init__(
            max_parallel=max_parallel,
            num_workers=num_workers,
            vram_safety=vram_safety,
            ram_safety=ram_safety,
        )
        self.features = features or ThreadFeatures()

    def dispatch(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        # How many at once, and with how many DataLoader workers. A complete
        # measured profile decides it; --max-parallel always wins; with
        # neither, everything runs at once and says what is missing.
        units, workers = self.resolve_layout(jobs, gpu_index)

        def run(slot: int, job: JobSpec) -> dict[str, Any]:
            stream = (
                torch.cuda.Stream()
                if self.features.streams and torch.cuda.is_available()
                else None
            )
            # No per-job monitor (monitor_gpu stays off), because these jobs
            # overlap: a per-job monitor samples the whole device, so K of them
            # would each report the card's total utilisation and energy as if
            # it were one job's. Concurrent strategies monitor once, below.
            opts = UnitOptions(gpu_index=gpu_index, num_workers=workers)
            with torch.cuda.stream(stream) if stream else nullcontext():
                result = ThreadsTrainer(opts).run(Unit(job, seed + slot))
            # A per-job column of this strategy's own: which slot ran it.
            result["thread_slot"] = slot
            return result

        # One monitor for the group, started before the clock and stopped after
        # it: with jobs overlapping, device-wide numbers only mean anything at
        # this level. `group_gpu_metrics` in the spec (True by default) is what
        # tells the rest of the tool to read them from here.
        monitor = GPUMonitor(interval_s=0.5, gpu_index=gpu_index)
        monitor.start()
        # The clock starts here, after the layout is decided and before any job
        # runs: what this executor claims to measure is the wall time of the
        # group, not of choosing how to lay it out.
        t0 = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=max(1, units)) as pool:
                results = list(pool.map(run, range(len(jobs)), jobs))
            t_group = time.perf_counter() - t0
        finally:
            monitor.stop()

        # Everything else about the row — the id, the executor, K, compile, the
        # totals — comes from what was already passed in.
        return results, self.finish(
            jobs,
            results,
            T_group=t_group,
            units=units,
            workers=workers,
            gpu_group=monitor.summary(),
            features=FEATURES.csv_str(self.features),
        )


# The declaration: what everything else reads about the strategy. Its columns
# — the feature signature for the group, which slot ran each job — appear in
# the two CSV headers because they are declared here; nothing in fugue is
# edited for it.
@register_strategy
class Threads(Strategy):
    slug = "threads"
    label = "Threads"
    dispatcher = ThreadsDispatcher
    trainer = ThreadsTrainer
    records = ("features",)
    records_job = ("thread_slot",)
    features_target = FEATURES
