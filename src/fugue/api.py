"""What a plugin imports: the one place to register anything with fugue.

A plugin is a module that fugue imports before it reads any registry — named in
``$FUGUE_PLUGINS`` (a dotted module or a file path) or declared by an installed
package under the ``fugue.plugins`` entry point. It only needs this module::

    from fugue.api import register_dataset, register_experiment, register_model

    @register_model("my_net")
    def build_my_net(n_classes, in_shape):
        ...

    register_experiment("my-ensemble", {"type": "ensemble", "model": "my_net", ...})

A plugin that keeps its heavy code out of the import names it by path instead
— ``MODELS.register("my_net", "my_lab.models:build_my_net")``, and
``declare_downloads`` for such a dataset's files — so registering imports no
torch.

Every name here is also importable from where it is defined; this module only
gathers them, so a plugin does not depend on the package's internal layout.

Importing this module costs no torch. The names whose definition needs torch
(``Trainer``, ``Dispatcher``, ``RunContext``, ``JobSpec``, ``Unit``, ``UnitOptions``,
``GPUMonitor``, ``SplitSpec``, ``register_split``, ``register_template_rule``,
``TemplateRule``, ``dataset_missing``, ``torchvision_split``) are resolved on
first access,
so a plugin that only registers models, datasets and experiments keeps
``fugue list`` and ``fugue run --help`` as cheap as they are without it.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from fugue.core.options import Features, Flag, RunOptions
from fugue.core.workloads import WorkloadStrategy, register_workload
from fugue.helpers.experiments import register_experiment
from fugue.helpers.optimizers import OptimizerSpec, register_optimizer
from fugue.helpers.paths import data_dir, offline
from fugue.helpers.registries import (
    DATASETS,
    MODELS,
    DatasetBundle,
    Download,
    declare_downloads,
    register_dataset,
    register_model,
)
from fugue.helpers.safety import DEFAULT_SAFETY
from fugue.helpers.tasks import TaskSpec, register_task
from fugue.strategies.catalog import Strategy, register_strategy

if TYPE_CHECKING:
    from fugue.helpers.datasets import dataset_missing, torchvision_split
    from fugue.helpers.hardware import GPUMonitor
    from fugue.helpers.splitting import SplitSpec, register_split
    from fugue.strategies.base import Dispatcher, RunContext
    from fugue.strategies.unified_model import TemplateRule, register_template_rule
    from fugue.training.trainer import JobSpec, Trainer, Unit, UnitOptions

#: Name -> module, for the names that import torch where they are defined.
_LAZY = {
    "Dispatcher": "fugue.strategies.base",
    "RunContext": "fugue.strategies.base",
    "Trainer": "fugue.training.trainer",
    "JobSpec": "fugue.training.trainer",
    "Unit": "fugue.training.trainer",
    "UnitOptions": "fugue.training.trainer",
    "GPUMonitor": "fugue.helpers.hardware",
    "SplitSpec": "fugue.helpers.splitting",
    "dataset_missing": "fugue.helpers.datasets",
    "torchvision_split": "fugue.helpers.datasets",
    "register_split": "fugue.helpers.splitting",
    "register_template_rule": "fugue.strategies.unified_model",
    "TemplateRule": "fugue.strategies.unified_model",
}

__all__ = [
    "DATASETS",
    "DEFAULT_SAFETY",
    "DatasetBundle",
    "Dispatcher",
    "Download",
    "Features",
    "Flag",
    "GPUMonitor",
    "JobSpec",
    "MODELS",
    "OptimizerSpec",
    "RunContext",
    "RunOptions",
    "SplitSpec",
    "Strategy",
    "TaskSpec",
    "TemplateRule",
    "Trainer",
    "Unit",
    "UnitOptions",
    "WorkloadStrategy",
    "data_dir",
    "dataset_missing",
    "declare_downloads",
    "offline",
    "register_dataset",
    "register_experiment",
    "register_model",
    "register_optimizer",
    "register_split",
    "register_strategy",
    "register_task",
    "register_template_rule",
    "register_workload",
    "torchvision_split",
]


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'fugue.api' has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
