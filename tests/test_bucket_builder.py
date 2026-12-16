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
