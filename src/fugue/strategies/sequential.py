"""The baseline: one job at a time, in the launching process.

Laid out like every strategy file: 1. the strategy, 2. the trainer, 3. the
transport to the process that trains (none here: it is this one), 4. the
strategy's own pieces (none).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fugue.helpers.layout import Budget, Layout, workers_for_concurrency
from fugue.strategies import catalog
from fugue.strategies.base import RunContext
from fugue.training.callbacks import Callback, GPUMonitorCallback
from fugue.training.trainer import JobSpec, Trainer, Unit, UnitOptions

# ── 1. Strategy ──────────────────────────────────────────────────────────────


class SequentialStrategy(catalog.Sequential):
    """Execute jobs sequentially on a single GPU."""

    def plan(
        self, jobs: list[JobSpec], budget: Budget, *, verbose: bool = True
    ) -> Layout:
        """One job at a time, so there is nothing to lay out: ``--max-parallel``
        has no meaning here and only ``--num-workers`` changes anything. One
        unit with one loader, under the same CPU rule as every other strategy."""
        return Layout(
            1, self._workers(workers_for_concurrency(1, cpus=budget.hardware.cpus))
        )

    def execute(self, units: list[Unit], run: RunContext) -> list[dict[str, Any]]:
        """One unit after another, in this process.

        The group is measured over the whole group, as it is for every other
        strategy (the framework's clock, see ``run_group``): the per-job
        windows do not tile it, since loading a dataset and building a model
        between jobs falls outside them.

        Each job keeps its own GPU window too (:class:`SequentialTrainer`):
        they run one at a time, so the device during one is that job's.
        Training takes ``--num-workers`` as given, None meaning one loader
        worker per CPU, while the group row records the planned figure.
        """
        opts = run.unit_options(num_workers=self._num_workers)
        return [row for unit in units for row in run.here(unit, opts)]


# ── 2. Trainer ───────────────────────────────────────────────────────────────


class SequentialTrainer(Trainer):
    """The common path, unchanged: the baseline every other strategy is
    measured against overrides no step.

    It adds one measurement, the device sampled over each job's training: a
    job that runs alone on the device is the one thing on it, so the device's
    utilisation and energy are that job's.
    """

    def __init__(
        self, opts: UnitOptions | None = None, callbacks: Sequence[Callback] = ()
    ) -> None:
        super().__init__(opts, callbacks)
        self.measures.append(GPUMonitorCallback(self.opts.gpu_index))
