"""A trainer departs from the common path only with its reason written down.

The asymmetries fixed in #51, #57 and #58-#60 went unnoticed because nothing
asked a strategy to say where it did something the others did not. The catalog
asks now, when it loads the trainer.
"""

from __future__ import annotations

import pytest

from fugue.strategies import catalog
from fugue.training.trainer import Trainer


def _declaration(trainer: type[Trainer]) -> type[catalog.Strategy]:
    class Probe(catalog.Strategy):
        slug = "probe"
        label = "Probe"
        dispatcher = "x:Y"

    Probe.trainer = trainer
    return Probe


def test_an_override_without_a_reason_is_refused() -> None:
    class Quiet(Trainer):
        def evaluate(self, state, loader):  # type: ignore[override]
            return super().evaluate(state, loader)

    with pytest.raises(TypeError, match=r"overrides \['evaluate'\] without a reason"):
        _declaration(Quiet).load_trainer()


def test_an_override_with_its_reason_loads() -> None:
    class Explained(Trainer):
        reasons = {"evaluate": "scores every member in one pass"}

        def evaluate(self, state, loader):  # type: ignore[override]
            return super().evaluate(state, loader)

    assert _declaration(Explained).load_trainer() is Explained


def test_a_reason_for_a_step_that_is_not_overridden_is_refused() -> None:
    class Stale(Trainer):
        reasons = {"compile": "no longer true"}

    with pytest.raises(TypeError, match=r"gives reasons for \['compile'\]"):
        _declaration(Stale).load_trainer()


def test_a_trainer_that_overrides_nothing_needs_no_reasons() -> None:
    class Plain(Trainer):
        pass

    assert _declaration(Plain).load_trainer() is Plain


@pytest.mark.parametrize("slug", catalog.strategy_slugs())
def test_every_built_in_trainer_explains_its_overrides(slug: str) -> None:
    trainer = catalog.get_strategy(slug).load_trainer()
    assert set(trainer.overridden()) == set(trainer.reasons)


def test_ray_tune_trainer_overrides_no_step() -> None:
    from fugue.strategies.ray import RayTuneTrainer

    catalog.check_reasons(RayTuneTrainer)
    assert RayTuneTrainer.overridden() == []


def test_ray_builds_each_jobs_loaders_like_every_other_strategy() -> None:
    """The actor keeps the dataset (``load_data``) and nothing else. Its loader
    cache keyed on the subsets' ids matched every job of a fixed split, so each
    one inherited the first job's shuffling generator and worker processes."""
    from fugue.strategies.ray import RayTrainer

    assert RayTrainer.overridden() == ["load_data"]
    assert RayTrainer.build_loaders is Trainer.build_loaders


@pytest.mark.parametrize("slug", ["seq", "mp"])
def test_the_baseline_and_mps_train_on_the_common_path(slug: str) -> None:
    assert catalog.get_strategy(slug).load_trainer().overridden() == []
