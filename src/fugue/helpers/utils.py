"""
Common utility functions for benchmark experiments.

Provides:
- Seed management for reproducibility
- Filesystem helpers
- Timestamp generation
- Device selection (CPU/CUDA)
"""

import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


class Utils:
    """
    Utility helpers for seeds, filesystem, timestamps, and device selection.
    """

    @staticmethod
    def set_seed(seed: int = 42, *, deterministic: bool = False) -> None:
        """
        Set random seeds for reproducibility across all frameworks.

        Seeding alone does not make a run reproducible here. Every execution
        path sets ``cudnn.benchmark = True``, which picks convolution
        algorithms by timing them the first time each shape is seen — so the
        algorithm chosen is a function of how contended the device was, which
        is the variable these experiments manipulate. For a wall-clock
        measurement that is the right trade and the project documents it as
        such; for a run whose *output* is being compared across strategies it
        is not, because a difference in final accuracy can then no longer be
        attributed to the strategy alone.

        ``deterministic`` closes that: it turns benchmark mode off and asks
        torch for deterministic kernels. Which mode a run used is recorded
        beside it — see :func:`HardwareInfo.get_env_info` — so a reader never
        has to guess.

        Args:
            seed: Random seed value to use
            deterministic: Ask for reproducible kernels here as well. Normally
                left alone — `fugue run --deterministic` sets it once for the
                process, which is the scope it belongs at.
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            Utils.set_determinism(True)

    @staticmethod
    def set_determinism(deterministic: bool) -> None:
        """Put torch in deterministic or in benchmark mode, and say which.

        Called once per process, not once per job: the seed is per job, the
        backend mode is not, and `set_seed` runs deep inside every executor
        where nothing knows what the run was asked for.
        """
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
        # Children inherit it: MPS spawns fresh interpreters and Ray starts its
        # own workers, and neither ran this call. They apply it through
        # `apply_inherited_determinism`.
        os.environ["FUGUE_DETERMINISTIC"] = "1" if deterministic else "0"
        # warn_only: a kernel with no deterministic implementation warns
        # instead of raising, so asking for determinism can never turn a
        # measurable run into a crashed one.
        torch.use_deterministic_algorithms(deterministic, warn_only=True)

    @staticmethod
    def apply_inherited_determinism() -> None:
        """Apply the mode the launching process chose, in a worker process.

        No-op when nothing was chosen (a library caller that never went
        through the CLI keeps torch's defaults).
        """
        value = os.environ.get("FUGUE_DETERMINISTIC")
        if value is not None:
            Utils.set_determinism(value == "1")

    @staticmethod
    def determinism_mode() -> str:
        """What the current process is set to, for the environment record."""
        return (
            "deterministic" if torch.backends.cudnn.deterministic else "cudnn_benchmark"
        )

    @staticmethod
    def safe_mkdir(p: Path) -> None:
        """
        Create directory and parents if they don't exist.

        Args:
            p: Path to directory to create
        """
        p.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def now_tag() -> str:
        """
        Generate microsecond-resolution timestamp tag to avoid collisions across processes.

        Returns:
            Timestamp string in format YYYYMMDD_HHMMSS_ffffff
        """
        return datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    @staticmethod
    def get_device(gpu_index: int = 0) -> tuple[torch.device, str]:
        """
        Get PyTorch device and device type string.

        Args:
            gpu_index: CUDA device index to select if available

        Returns:
            Tuple of (torch.device, device_type_string)
        """
        if torch.cuda.is_available():
            torch.cuda.set_device(gpu_index)
            dev = torch.device(f"cuda:{gpu_index}")
            return dev, "cuda"
        return torch.device("cpu"), "cpu"

    @staticmethod
    def make_worker_init_fn(seed: int):
        """
        Create a worker_init_fn that seeds numpy/random per DataLoader worker.

        Args:
            seed: Base random seed

        Returns:
            Function that accepts worker_id and seeds RNGs accordingly
        """

        def fn(worker_id: int):
            worker_seed = seed + worker_id
            random.seed(worker_seed)
            np.random.seed(worker_seed % (2**32))

        return fn
