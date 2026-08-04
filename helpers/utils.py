"""
Common utility functions for benchmark experiments.

Provides:
- Seed management for reproducibility
- Filesystem helpers
- Timestamp generation
- Device selection (CPU/CUDA)
"""

import functools
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def _seed_dataloader_worker(worker_id: int, seed: int) -> None:
    """Seed a DataLoader worker's RNGs.

    Defined at module level (not a closure) so it is picklable for
    ``forkserver``/``spawn`` DataLoader contexts used by the Ray executor.
    ``fork`` inherits memory and does not require this, but Ray Tune trials
    must not fork DataLoader workers (deadlocks under recent CUDA/Python).
    """
    worker_seed = seed + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed % (2**32))


class Utils:
    """
    Utility helpers for seeds, filesystem, timestamps, and device selection.
    """

    @staticmethod
    def set_seed(seed: int = 42) -> None:
        """
        Set random seeds for reproducibility across all frameworks.

        Args:
            seed: Random seed value to use
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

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

        return functools.partial(_seed_dataloader_worker, seed=seed)
