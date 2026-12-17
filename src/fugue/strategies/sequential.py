"""The baseline: one job at a time, in the launching process.

Laid out like every strategy file: 1. the strategy, 2. the trainer, 3. the
transport to the process that trains (none here: it is this one), 4. the
strategy's own pieces (none).
"""

from __future__ import annotations

from typing import Any

from fugue.helpers.layout import Budget, Layout, workers_for_concurrency
from fugue.strategies import catalog
from fugue.strategies.base import RunContext
from fugue.training.trainer import JobSpec, Trainer, Unit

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
        strategy (the framework's clock, see ``run_group``). Its energy used to
        be the sum of the per-job windows, and those windows do not tile the
        group: between one job and the next this strategy loads a dataset,
        builds a model and tears the previous one down, and nothing sampled
        the device during it. Measured over the recorded campaign that gap is
        48 s of 493 s at the median — an undercount of about 2.5 % of the
        group's energy, and never more than 7.4 %. Small, but it is the
        denominator of every energy ratio in the comparison.

        Each job keeps its own GPU window too (``group_gpu_metrics=False``):
        they run one at a time, so the device during one is that job's.
        Training takes ``--num-workers`` as given, None meaning one loader
        worker per CPU, while the group row records the planned figure.
        """
        opts = run.unit_options(num_workers=self._num_workers)
        return [row for unit in units for row in run.here(unit, opts)]


# ── 2. Trainer ───────────────────────────────────────────────────────────────


class SequentialTrainer(Trainer):
    """The common path, unchanged: the baseline every other strategy is
    measured against overrides no step."""
