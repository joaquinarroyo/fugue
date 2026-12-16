"""fugue — GPU concurrency benchmarks for neural network training.

The distribution is ``fugue-bench`` on PyPI, because ``fugue`` there is an
unrelated distributed-computing project. The import name and the CLI stay
``fugue``, which is what the tool is called everywhere else.

Nothing is re-exported here on purpose. The public surface is the ``fugue``
command (see ``fugue.core.commands``) and, for plugins, ``fugue.api``: the one
module a plugin imports to register models, datasets, experiments, workloads
and strategies. Importing this package pulls in nothing heavy — ``torch`` and
``ray`` are imported inside the functions that need them, so that CI can run
without them.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
