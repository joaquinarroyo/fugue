"""Tests for helpers.utils."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from fugue.helpers.utils import Utils


def test_set_seed_makes_numpy_deterministic() -> None:
    Utils.set_seed(123)
    a = np.random.rand(5)
    Utils.set_seed(123)
    b = np.random.rand(5)
    assert np.allclose(a, b)


def test_set_seed_different_seeds_diverge() -> None:
    Utils.set_seed(1)
    a = np.random.rand(5)
    Utils.set_seed(2)
    b = np.random.rand(5)
    assert not np.allclose(a, b)


def test_safe_mkdir_creates_nested(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "c"
    Utils.safe_mkdir(target)
    assert target.is_dir()


def test_safe_mkdir_idempotent(tmp_path: Path) -> None:
    target = tmp_path / "x"
    Utils.safe_mkdir(target)
    Utils.safe_mkdir(target)  # must not raise
    assert target.is_dir()


def test_now_tag_format() -> None:
    tag = Utils.now_tag()
    assert re.fullmatch(r"\d{8}_\d{6}_\d{6}", tag), tag


def test_now_tag_unique_across_calls() -> None:
    tags = {Utils.now_tag() for _ in range(50)}
    # microsecond resolution should make collisions extremely rare
    assert len(tags) >= 45


def test_make_worker_init_fn_seeds_deterministically() -> None:
    fn = Utils.make_worker_init_fn(seed=10)
    fn(0)
    a = np.random.rand(3)
    fn(0)
    b = np.random.rand(3)
    assert np.allclose(a, b)
