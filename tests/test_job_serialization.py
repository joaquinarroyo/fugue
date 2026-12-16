"""Tests for the Unit / JobSpec ``to_dict`` / ``from_dict`` round-trip.

This contract is critical: Ray crosses process boundaries, so any field that
fails to round-trip silently corrupts what the worker actually trains.
"""

from __future__ import annotations

from fugue.helpers.splitting import SplitSpec
from fugue.training.trainer import JobSpec, Unit


def _full_job() -> JobSpec:
    return JobSpec(
        job_id="E12_t3",
        exp_id="E12",
        dataset="cifar10",
        model="resnet18",
        batch_size=64,
        epochs=10,
        lr=0.001,
        split=SplitSpec(kind="holdout", split_id=3, seed=7, k=5, holdout=0.25),
        amp=True,
        optimizer="sgd",
        optimizer_kwargs=(("momentum", 0.9), ("weight_decay", 0.0001)),
        task="classification",
        compile=True,
    )


def test_round_trip_preserves_all_fields() -> None:
    job = _full_job()
    d = Unit(job, 42).to_dict()
    unit = Unit.from_dict(d)
    assert unit.job == job
    assert unit.seed == 42


def test_round_trip_preserves_split_subfields() -> None:
    job = _full_job()
    d = Unit(job, 0).to_dict()
    restored = Unit.from_dict(d).job
    assert restored.split.kind == "holdout"
    assert restored.split.split_id == 3
    assert restored.split.seed == 7
    assert restored.split.k == 5
    assert restored.split.holdout == 0.25


def test_optimizer_kwargs_remain_hashable_tuple() -> None:
    job = _full_job()
    d = Unit(job, 0).to_dict()
    restored = Unit.from_dict(d).job
    assert isinstance(restored.optimizer_kwargs, tuple)
    # All inner pairs are tuples too — required for hashability
    for pair in restored.optimizer_kwargs:
        assert isinstance(pair, tuple)
    # Frozen dataclass with hashable fields → must be hashable end-to-end
    hash(restored)


def test_default_optional_fields_survive_round_trip() -> None:
    # Minimal JobSpec: only required fields, optionals at default
    job = JobSpec(
        job_id="x",
        exp_id="E01",
        dataset="mnist",
        model="mlp",
        batch_size=32,
        epochs=1,
        lr=0.01,
        split=SplitSpec(kind="fixed"),
    )
    d = Unit(job, 1).to_dict()
    restored = Unit.from_dict(d).job
    assert restored == job
    assert restored.amp is True  # default
    assert restored.optimizer == "adamw"  # default
    assert restored.optimizer_kwargs == ()  # default
    assert restored.task == "classification"  # default
    assert restored.compile is False  # default


def test_dict_is_json_serializable() -> None:
    """Ray serializes via pickle, but JSON-friendliness is a stronger check."""
    import json

    job = _full_job()
    d = Unit(job, 0).to_dict()
    encoded = json.dumps(d)
    decoded = json.loads(encoded)
    restored = Unit.from_dict(decoded).job
    assert restored == job
