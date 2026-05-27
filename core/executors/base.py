"""Abstract base class and shared helpers for execution strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from helpers.hardware import get_free_vram_mb
from helpers.training import JobSpec


class ExecutionStrategy(ABC):
    """Abstract base class for execution strategies."""

    @abstractmethod
    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute a list of jobs using a specific execution strategy.

        Args:
            jobs: List of JobSpec instances to execute
            gpu_index: CUDA device index to use
            seed: Base random seed for reproducibility

        Returns:
            Tuple of (results list, group_metrics dict)
        """
        ...

    @staticmethod
    def _build_group_metrics(
        group_id: str,
        executor: str,
        results: list[dict[str, Any]],
        T_group: float,
        K: int,
        gpu_group: dict[str, Any],
        eff_parallel: int,
        effective_nw: int,
        compile: bool = False,
        scheduler: str | None = None,
    ) -> dict[str, Any]:
        """Build the group-level metrics dict from a completed parallel run."""
        total_samples = sum(r.get("total_samples", 0) for r in results)
        throughput_group = total_samples / T_group if T_group > 0 else 0.0
        return {
            "group_id": group_id,
            "T_group": T_group,
            "total_samples": total_samples,
            "throughput_group": throughput_group,
            "energy_group": gpu_group.get("energy_j"),
            "gpu_util_mean": gpu_group.get("gpu_util_mean"),
            "gpu_util_max": gpu_group.get("gpu_util_max"),
            "vram_peak_mb": gpu_group.get("vram_peak_mb"),
            "K": K,
            "executor": executor,
            "compile": compile,
            "max_parallel": eff_parallel,
            "num_workers": effective_nw,
            "scheduler": scheduler,
        }

    @staticmethod
    def _vram_fits(required_mb: float, gpu_index: int, safety: float = 0.95) -> bool:
        """Whether ``required_mb`` is at most ``safety``× the free VRAM on ``gpu_index``.

        Returns True when NVML cannot be queried (no way to validate, optimistic
        behaviour matching the rest of the codebase).
        """
        free = get_free_vram_mb(gpu_index)
        if free is None:
            return True
        return required_mb <= free * safety

    @staticmethod
    def _mps_ram(profile: dict, compile_mode: bool) -> float:
        """Return first-process RAM for MPS executor (cold page-cache cost)."""
        if compile_mode and "ram_mb_compiled" in profile:
            return profile["ram_mb_compiled"]
        return profile["ram_mb"]

    @staticmethod
    def _mps_ram_marginal(profile: dict, compile_mode: bool) -> float | None:
        """Return marginal RAM for MPS executor (warm page-cache cost). None if not profiled."""
        if compile_mode:
            return profile.get(
                "ram_mb_marginal_compiled", profile.get("ram_mb_marginal")
            )
        return profile.get("ram_mb_marginal")

    @staticmethod
    def _ray_ram(profile: dict, compile_mode: bool) -> float:
        """Return first-actor RAM for Ray executor (cold cost). Falls back to subprocess profile."""
        if compile_mode:
            return profile.get(
                "ram_mb_ray_compiled", profile.get("ram_mb_compiled", profile["ram_mb"])
            )
        return profile.get("ram_mb_ray", profile["ram_mb"])

    @staticmethod
    def _is_heterogeneous(jobs: list[JobSpec]) -> bool:
        """True when jobs span more than one (model, dataset) — i.e. multi_model."""
        if not jobs:
            return False
        head = (jobs[0].model.lower(), jobs[0].dataset)
        return any((j.model.lower(), j.dataset) != head for j in jobs)

    @staticmethod
    def _ray_ram_marginal(profile: dict, compile_mode: bool) -> float | None:
        """Return marginal RAM per additional Ray actor (warm cost). None if not profiled.

        For compiled jobs, always returns None so the estimator uses the uniform
        model with ram_first as the per-actor cost.  Rationale: torch.compile
        spawns triton daemon subprocesses per actor; when N actors compile
        simultaneously each pays the full compilation spike independently — there
        is no page-cache sharing benefit for the compilation overhead.
        """
        if compile_mode:
            return None
        return profile.get("ram_mb_ray_marginal")
