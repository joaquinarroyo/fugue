"""What is not the strategy goes through one path, the same for every executor.

The optimizer implementation, the process environment, the determinism mode,
evaluation and what --resume counts as done used to differ by executor in ways
none of them chose: fused kernels for the unified model only, the allocator
config for MPS and Ray only, --deterministic only in the launching process.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from fugue.helpers.optimizer_builders import zero_momentum_buffers
from fugue.helpers.optimizers import build_optimizer
from fugue.helpers.stacked_optim import StackedSGD


def test_the_generic_builder_never_asks_for_fused_off_cuda() -> None:
    """Fused kernels are CUDA's; on CPU the builder leaves torch's default."""
    opt = build_optimizer("sgd", nn.Linear(2, 2).parameters(), lr=0.1, momentum=0.9)
    assert not opt.param_groups[0].get("fused")


def test_a_foreach_request_cannot_clash_with_fused() -> None:
    """torch rejects fused and foreach together; the builder owns the choice."""
    opt = build_optimizer("sgd", nn.Linear(2, 2).parameters(), lr=0.1, foreach=True)
    assert opt.param_groups[0]["lr"] == 0.1


def test_fused_sgd_gets_zero_momentum_buffers_up_front() -> None:
    """pytorch #201615: a skipped first step left fused SGD's buffer garbage."""
    model = nn.Linear(3, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    opt.param_groups[0]["fused"] = True  # what a CUDA build would carry
    zero_momentum_buffers(opt)
    for p in model.parameters():
        buf = opt.state[p]["momentum_buffer"]
        assert torch.equal(buf, torch.zeros_like(p))


def test_dampening_with_fused_sgd_is_refused() -> None:
    model = nn.Linear(3, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, dampening=0.1)
    opt.param_groups[0]["fused"] = True
    with pytest.raises(ValueError):
        zero_momentum_buffers(opt)


def _stacked(k: int = 2) -> StackedSGD:
    p = nn.Parameter(torch.zeros(k, 3))
    p.grad = torch.ones(k, 3)
    vec = lambda v: torch.full((k,), v)  # noqa: E731
    return StackedSGD([p], lr=vec(0.1), momentum=vec(0.0), weight_decay=vec(0.0))


def test_the_stacked_optimizer_only_claims_amp_scaling_where_fused_runs() -> None:
    assert _stacked()._step_supports_amp_scaling is False  # CPU: no fused inner


def test_grad_scaler_attributes_reach_the_inner_optimizer() -> None:
    """GradScaler sets grad_scale/found_inf on the optimizer it was given;
    the kernels that read them belong to the inner one."""
    opt = _stacked()
    opt._step_supports_amp_scaling = True  # as on CUDA, with a fused inner
    seen: dict[str, object] = {}

    def spy(*a, **kw):
        seen.update(
            grad_scale=getattr(opt._inner, "grad_scale", None),
            found_inf=getattr(opt._inner, "found_inf", None),
        )

    opt._inner.step = spy  # type: ignore[method-assign]
    opt.grad_scale = torch.tensor(2.0)  # type: ignore[attr-defined]
    opt.found_inf = torch.tensor(0.0)  # type: ignore[attr-defined]
    opt.step()
    assert float(seen["grad_scale"]) == 2.0  # type: ignore[arg-type]
    assert not hasattr(opt._inner, "grad_scale")


def test_determinism_reaches_child_processes_through_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fugue.helpers.utils import Utils

    # setenv registers the variable for undo even when it was absent, so the
    # process leaves this test as it came in.
    monkeypatch.setenv("FUGUE_DETERMINISTIC", "0")
    saved = (
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.are_deterministic_algorithms_enabled(),
    )
    Utils.set_determinism(True)
    try:
        assert os.environ["FUGUE_DETERMINISTIC"] == "1"
        torch.backends.cudnn.deterministic = False  # a fresh child's state
        Utils.apply_inherited_determinism()
        assert torch.backends.cudnn.deterministic is True
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[:2]
        torch.use_deterministic_algorithms(saved[2], warn_only=True)


def test_evaluation_runs_on_the_uncompiled_module() -> None:
    """A compiled model would capture eval graphs inside the clock."""
    from fugue.training.trainer import evaluate_model

    class Wrapped(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._orig_mod = nn.Linear(2, 2)

        def forward(self, x):  # pragma: no cover - must not be called
            raise AssertionError("evaluated the compiled wrapper")

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.randn(4, 2), torch.tensor([0, 1, 0, 1])),
        batch_size=2,
    )
    out = evaluate_model(Wrapped(), loader, torch.device("cpu"))
    assert set(out) >= {"loss", "acc"}


def _groups_csv(tmp_path: Path, **row: str) -> Path:
    base = {
        "exp_id": "E01",
        "executor": "mp",
        "compile": "False",
        "compile_mode": "",
        "drop_last": "True",
        "timestamp": "20261201_000000",
        "features": "",
        "scheduler": "",
        "gpu_name": "Tesla T4",
        "num_workers": "8.0",
        "max_parallel": "3",
    }
    base.update(row)
    path = tmp_path / "master_groups.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(base))
        w.writeheader()
        w.writerow(base)
    return path


def test_resume_does_not_count_another_cards_rows(tmp_path: Path) -> None:
    from fugue.core.campaign import done_count
    from fugue.core.options import RunOptions

    path = _groups_csv(tmp_path)
    cell = RunOptions(exp="E01", executor="mp", num_workers=8)
    assert done_count(cell, "2026", path, gpu_name="Tesla T4") == 1
    assert done_count(cell, "2026", path, gpu_name="NVIDIA L4") == 0


def test_resume_compares_the_pinned_layout_as_numbers(tmp_path: Path) -> None:
    from fugue.core.campaign import done_count
    from fugue.core.options import RunOptions

    path = _groups_csv(tmp_path)
    cell = RunOptions(exp="E01", executor="mp")
    assert done_count(cell.replace(num_workers=8), "2026", path) == 1
    assert done_count(cell.replace(num_workers=5), "2026", path) == 0
    # Not pinned: whatever the estimate chose counts.
    assert done_count(cell, "2026", path) == 1


def test_resume_does_not_count_another_seed_or_definition(tmp_path: Path) -> None:
    from fugue.core.campaign import done_count
    from fugue.core.options import RunOptions

    path = _groups_csv(tmp_path, seed="7", split_seed="1", config_id="abc")
    cell = RunOptions(exp="E01", executor="mp", seed=7, split_seed=1)
    assert done_count(cell, "2026", path, config="abc") == 1
    assert done_count(cell.replace(seed=42), "2026", path, config="abc") == 0
    assert done_count(cell.replace(split_seed=0), "2026", path, config="abc") == 0
    assert done_count(cell, "2026", path, config="def") == 0


def test_rows_without_a_seed_count_for_the_default_one(tmp_path: Path) -> None:
    from fugue.core.campaign import done_count
    from fugue.core.options import RunOptions

    path = _groups_csv(tmp_path)
    cell = RunOptions(exp="E01", executor="mp")
    assert done_count(cell, "2026", path, config="abc") == 1
    assert done_count(cell.replace(seed=7), "2026", path, config="abc") == 0


def test_the_config_id_follows_what_is_trained() -> None:
    from fugue.helpers.experiments import config_id

    cfg = {"model": "mlp", "epochs": 5, "models": [{"lr": 0.1}]}
    assert config_id(cfg) == config_id(
        {**cfg, "notes": "x", "record": {"size": "small"}}
    )
    assert config_id(cfg) != config_id({**cfg, "epochs": 6})
    assert config_id(cfg) != config_id({**cfg, "models": [{"lr": 0.2}]})
    # A hyperparameter that shares the name of a description is still one.
    sizes = [config_id({"search_space": {"size": [n]}}) for n in (64, 128)]
    assert sizes[0] != sizes[1]


def test_record_fields_leave_the_config_id_as_a_top_level_size_left_it() -> None:
    """The thesis's experiments moved ``size`` into ``record``; a run recorded
    before has the same config_id, so ``--resume`` still counts it."""
    from fugue.helpers.experiments import config_id

    trained = {"model": "resnet18", "dataset": "cifar10", "epochs": 10}
    before = {k: v for k, v in {**trained, "size": "medium"}.items() if k != "size"}
    assert config_id({**trained, "record": {"size": "medium"}}) == config_id(before)
