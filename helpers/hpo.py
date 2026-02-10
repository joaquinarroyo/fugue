# helpers/hpo.py
"""Hyperparameter search utilities."""

from typing import Dict, List, Any, Optional
import itertools
import random


def search_space(
    space: Dict[str, List[Any]],
    mode: str = "grid",
    n_trials: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Unified hyperparameter search generator.

    Args:
        space: mapping parameter names -> list of possible values
        mode: either "grid" or "random". If "grid", returns the full grid;
            if "random", returns `n_trials` random samples (with `seed`).
        n_trials: required when `mode=="random"`.
        seed: RNG seed for reproducibility in random mode.

    Returns:
        List of parameter dictionaries.

    Examples:
        >>> search_space({"lr": [1e-3, 1e-4], "bs": [32, 64]}, mode="grid")
        >>> search_space({"lr": [1e-3, 1e-4], "bs": [32, 64]}, mode="random", n_trials=3)
    """
    keys = list(space.keys())
    match mode:
        case "grid":
            values = list(space.values())
            combinations = itertools.product(*values)
            return [dict(zip(keys, comb)) for comb in combinations]
        case "random":
            if n_trials is None:
                raise ValueError("n_trials must be provided for random mode")
            rng = random.Random(seed)
            trials: List[Dict[str, Any]] = []
            for _ in range(n_trials):
                trial = {k: rng.choice(space[k]) for k in keys}
                if trial in trials:
                    continue  # avoid duplicates
                trials.append(trial)
            return trials
        case _:
            raise ValueError(f"Unknown GridSearch mode: {mode}")
