"""The unified model's bucket builder and its template rules.

``build_bucket_model`` is the one way a bucket's ``MultiModel`` is assembled
(the trainer and the precompile helper both go through it), and
``settle_template`` finishes it once the compile decision is made. The rules
it applies come from ``TEMPLATE_RULES``, a registry a plugin can add to.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from fugue.strategies.unified_model import (
    TEMPLATE_RULES,
    MultiModel,
    TemplateRule,
    build_bucket_model,
    register_template_rule,
    settle_template,
)

CPU = torch.device("cpu")
K = 3


def _cnn() -> nn.Module:
    """A member with what the built-in rules look for: an in-place ReLU and a
    plain 1x1 convolution."""
    return nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1),
        nn.BatchNorm2d(4),
        nn.ReLU(inplace=True),
        nn.Conv2d(4, 4, 1),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, 2),
    )


def _members(k: int = K) -> list[nn.Module]:
    torch.manual_seed(0)
    return [_cnn() for _ in range(k)]


@pytest.fixture
def isolated_rules(monkeypatch: pytest.MonkeyPatch):
    """Registrations made by a test do not outlive it."""
    monkeypatch.setattr(TEMPLATE_RULES, "_entries", dict(TEMPLATE_RULES._entries))
    return TEMPLATE_RULES


def test_the_builder_stacks_every_member_on_the_device_in_train_mode() -> None:
    members = _members()
    multi = build_bucket_model(
        members, "classification", CPU, use_streams=False, use_vmap=True
    )
    assert isinstance(multi, MultiModel) and multi.training
    assert multi._use_vmap
    one = sum(p.numel() for p in members[0].parameters())
    assert sum(p.numel() for p in multi._vparams.values()) == K * one
    # Same tensors as building the MultiModel by hand: the builder only adds
    # the device and the mode.
    by_hand = MultiModel(copy.deepcopy(_members()), task="classification")
    for (ka, a), (kb, b) in zip(
        multi._vparams.items(), by_hand._vparams.items(), strict=True
    ):
        assert ka == kb and torch.equal(a, b)


def test_without_vmap_the_builder_keeps_the_members_as_they_are() -> None:
    multi = build_bucket_model(
        _members(), "classification", CPU, use_streams=True, use_vmap=False
    )
    assert not multi._use_vmap and len(multi.models) == K
    assert multi.training


def test_settling_an_eager_template_applies_every_eager_rule_and_frees_it() -> None:
    multi = build_bucket_model(
        _members(), "classification", CPU, use_streams=False, use_vmap=True
    )
    x = torch.randn(K, 2, 3, 8, 8)
    multi.eval()
    before = multi.forward_per_sub(x)
    applied = settle_template(multi)
    assert applied == ["out_of_place_activations", "pointwise_convs_as_matmul"]
    assert all(p.device.type == "meta" for p in multi._base.parameters())
    # A rule changes how a module computes, never what.
    torch.testing.assert_close(multi.forward_per_sub(x), before)


def test_a_compiled_bucket_only_gets_the_rules_declared_for_compile() -> None:
    multi = build_bucket_model(
        _members(), "classification", CPU, use_streams=False, use_vmap=True
    )
    multi._compiled = True
    assert settle_template(multi) == ["pointwise_convs_as_matmul"]


def test_a_bucket_without_vmap_has_no_template_to_settle() -> None:
    multi = build_bucket_model(
        _members(1), "classification", CPU, use_streams=False, use_vmap=True
    )
    assert settle_template(multi) == []


def test_a_rule_name_is_registered_once(isolated_rules) -> None:
    with pytest.raises(ValueError, match="already registered"):
        register_template_rule(
            TemplateRule(
                "out_of_place_activations", lambda m: m, eager=True, compiled=True
            )
        )


def test_a_plugin_rule_is_applied_after_the_built_ins(isolated_rules) -> None:
    seen: list[nn.Module] = []

    def mark(model: nn.Module) -> nn.Module:
        seen.append(model)
        return model

    register_template_rule(
        TemplateRule("plugin_mark", mark, eager=True, compiled=False)
    )
    multi = build_bucket_model(
        _members(), "classification", CPU, use_streams=False, use_vmap=True
    )
    base = multi._base
    assert settle_template(multi)[-1] == "plugin_mark"
    assert seen == [base]


# ── BucketBuilder: one bucket's state, assembled in step order ───────────────


@pytest.fixture
def smoke(monkeypatch: pytest.MonkeyPatch):
    """The synthetic plugin's model and datasets, registered for this test."""
    import runpy
    from pathlib import Path

    from fugue.helpers.registries import DATASETS, MODELS

    monkeypatch.setattr(MODELS, "_entries", dict(MODELS._entries))
    monkeypatch.setattr(DATASETS, "_entries", dict(DATASETS._entries))
    runpy.run_path(str(Path(__file__).with_name("smoke_plugin.py")))


def _smoke_jobs(k: int = K, **over):
    from fugue.helpers.splitting import SplitSpec
    from fugue.training.trainer import JobSpec

    return [
        JobSpec(  # type: ignore[arg-type]
            **{
                "job_id": f"j{i}",
                "exp_id": "bb",
                "dataset": "smoke_clf",
                "model": "smoke_net",
                "batch_size": 16,
                "epochs": 1,
                "lr": 0.01,
                "amp": False,
                "split": SplitSpec(kind="fixed"),
                **over,
            }
        )
        for i in range(k)
    ]


def _trainer():
    from fugue.strategies.unified_model import UnifiedModelTrainer
    from fugue.training.trainer import UnitOptions

    return UnifiedModelTrainer(UnitOptions(num_workers=0))


@pytest.mark.parametrize("lockstep_path", [False, True])
def test_the_bucket_builder_assembles_a_whole_bucket(smoke, lockstep_path) -> None:
    from fugue.strategies.unified_model import BucketBuilder
    from fugue.training.trainer import Unit

    trainer = _trainer()
    unit = Unit(tuple(_smoke_jobs()), (0, 1, 2))
    state = BucketBuilder(
        trainer,
        unit,
        trainer.load_data(unit),
        lockstep_path=lockstep_path,
    ).build()

    assert isinstance(state.multi, MultiModel)
    assert state.shared_loader and len({id(dl) for dl in state.loaders}) == 1
    assert state.precompile_spec is None  # nothing compiles on a CPU
    assert state.features.csv() == "vf:1,s:1,fl:1"
    assert state.fused_loss is True
    assert state.max_epochs == [1, 1, 1] and state.active_count == K
    assert state.can_run_lockstep
    assert state.opt_fused.param_groups and state.scaler is None  # no AMP on CPU
    assert state.unit == unit
    if lockstep_path:
        assert state.epoch_mask.numel() == 0 and state.epochs_done == []
    else:
        assert state.epoch_mask.tolist() == [1.0] * K
        assert state.epochs_done == [0] * K


def test_setup_builds_the_bucket_through_the_builder(smoke, monkeypatch) -> None:
    from fugue.strategies import unified_model as um
    from fugue.training.trainer import Unit

    built: list[int] = []
    original = um.BucketBuilder.build

    def counting(self):
        built.append(len(self.jobs))
        return original(self)

    monkeypatch.setattr(um.BucketBuilder, "build", counting)
    state = _trainer().setup(Unit(tuple(_smoke_jobs()), (0, 1, 2)))
    assert built == [K]
    assert state.single_bucket and state.lockstep_run


def test_a_bucket_trained_beside_others_takes_the_bucket_dispatcher(smoke) -> None:
    """The lockstep fast path is for a bucket alone in its process: one that
    shares the process round-robins with the others through the dispatcher."""
    from fugue.training.trainer import Unit

    state = _trainer().setup(Unit(tuple(_smoke_jobs()), (0, 1, 2)), alone=False)
    assert not state.single_bucket and not state.lockstep_run
    assert state.epochs_done == [0] * K


def test_the_unified_trainer_runs_a_unit_like_any_trainer(smoke) -> None:
    """``run(unit)`` trains one bucket and returns one row per member: the
    same contract as the base trainer's, for a unit of K."""
    from fugue.training.trainer import Unit

    jobs = _smoke_jobs()
    rows = _trainer().run(Unit(tuple(jobs), (0, 1, 2)))
    assert [r["job_id"] for r in rows] == [j.job_id for j in jobs]
    assert [r["seed"] for r in rows] == [0, 1, 2]
    assert all(r["final_val_acc"] is not None for r in rows)
    assert all(r["total_time_s"] > 0 for r in rows)
