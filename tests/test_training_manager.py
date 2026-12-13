"""Tests for helpers.TrainingManager on CPU.

The training loop needs a GPU to be worth timing, but not to be worth checking:
the optimizer/scaler/criterion wiring, the compile gate, the DataLoader
construction and the Ray round-trip are all ordinary code that decides what
the GPU will then execute.

The opt-in kwargs matter especially. These helpers are shared by seq, MPS and
Ray, so a default flipped here changes the historical baselines those runs are
compared against — the reason the project's rule is that any non-neutral change
arrives as an opt-in argument.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from fugue.helpers.splitting import SplitSpec
from fugue.helpers.training import JobSpec, TrainingManager


def _job(**over: Any) -> JobSpec:
    base: dict[str, Any] = dict(
        job_id="j1",
        exp_id="E01",
        dataset="cifar10",
        model="simplecnn",
        batch_size=4,
        epochs=1,
        lr=0.05,
        amp=False,
        split=SplitSpec(kind="fixed"),
    )
    base.update(over)
    return JobSpec(**base)


CPU = torch.device("cpu")


# ── Optimizer / scaler / criterion ───────────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "cls"),
    [
        ("sgd", torch.optim.SGD),
        ("adam", torch.optim.Adam),
        ("adamw", torch.optim.AdamW),
    ],
)
def test_each_supported_optimizer_is_built(name: str, cls: type) -> None:
    model = nn.Linear(3, 2)
    opt, _, _ = TrainingManager._make_optimizer_scaler_crit(
        _job(optimizer=name), model, CPU
    )
    assert isinstance(opt, cls)


def test_optimizer_name_is_case_insensitive() -> None:
    opt, _, _ = TrainingManager._make_optimizer_scaler_crit(
        _job(optimizer="AdamW"), nn.Linear(2, 2), CPU
    )
    assert isinstance(opt, torch.optim.AdamW)


def test_an_unknown_optimizer_fails_loudly() -> None:
    """Silently falling back would make an HPO sweep report results for an
    optimizer it never used."""
    with pytest.raises(ValueError, match="unknown optimizer 'lion'"):
        TrainingManager._make_optimizer_scaler_crit(
            _job(optimizer="lion"), nn.Linear(2, 2), CPU
        )


def test_the_learning_rate_reaches_the_optimizer() -> None:
    opt, _, _ = TrainingManager._make_optimizer_scaler_crit(
        _job(lr=0.123), nn.Linear(2, 2), CPU
    )
    assert opt.param_groups[0]["lr"] == pytest.approx(0.123)


def test_optimizer_kwargs_are_forwarded() -> None:
    opt, _, _ = TrainingManager._make_optimizer_scaler_crit(
        _job(optimizer="sgd", optimizer_kwargs=(("momentum", 0.9),)),
        nn.Linear(2, 2),
        CPU,
    )
    assert opt.param_groups[0]["momentum"] == pytest.approx(0.9)


def test_regression_uses_mse_and_classification_cross_entropy() -> None:
    _, _, crit = TrainingManager._make_optimizer_scaler_crit(
        _job(task="regression"), nn.Linear(2, 2), CPU
    )
    assert isinstance(crit, nn.MSELoss)
    _, _, crit = TrainingManager._make_optimizer_scaler_crit(
        _job(task="classification"), nn.Linear(2, 2), CPU
    )
    assert isinstance(crit, nn.CrossEntropyLoss)


def test_language_modeling_shares_the_cross_entropy_criterion() -> None:
    _, _, crit = TrainingManager._make_optimizer_scaler_crit(
        _job(task="language_modeling"), nn.Linear(2, 2), CPU
    )
    assert isinstance(crit, nn.CrossEntropyLoss)


@pytest.mark.parametrize("amp", [True, False])
def test_the_amp_scaler_follows_the_job_and_not_the_device(amp: bool) -> None:
    _, scaler, _ = TrainingManager._make_optimizer_scaler_crit(
        _job(amp=amp), nn.Linear(2, 2), CPU
    )
    assert (scaler is not None) == amp
    if scaler is not None:
        assert scaler.is_enabled()


# ── Compile gate ─────────────────────────────────────────────────────────────


def test_a_job_that_asks_for_it_is_compiled_on_any_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its row says ``compile=True``, so running it eagerly would mislabel it."""
    monkeypatch.setattr(torch, "compile", lambda model, mode: ("compiled", mode))
    job = _job(compile=True)
    out = TrainingManager.maybe_compile(nn.Linear(2, 2), job, CPU)
    assert out == ("compiled", job.compile_mode)  # type: ignore[comparison-overlap]


def test_compile_is_skipped_when_not_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "compile", lambda *a, **k: "compiled")
    model = nn.Linear(2, 2)
    assert TrainingManager.maybe_compile(model, _job(compile=False), CPU) is model


def test_compile_uses_the_mode_the_job_carries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every executor compiles in the job's mode, reduce-overhead unless the run
    asked for another. The 2026 campaign compiled seq/MPS/Ray with default and
    the unified model with reduce-overhead, so the comparison measured both."""
    seen: dict[str, Any] = {}

    def spy(model: nn.Module, mode: str = "default") -> nn.Module:
        seen["mode"] = mode
        return model

    monkeypatch.setattr(torch, "compile", spy)
    cuda = torch.device("cuda")
    TrainingManager.maybe_compile(nn.Linear(2, 2), _job(compile=True), cuda)
    assert seen["mode"] == "reduce-overhead"

    TrainingManager.maybe_compile(
        nn.Linear(2, 2), _job(compile=True, compile_mode="default"), cuda
    )
    assert seen["mode"] == "default"


def test_the_recorded_mode_is_blank_when_nothing_compiled() -> None:
    """A mode next to ``compile=False`` would describe a run that never happened."""
    on = TrainingManager.job_record_fields(_job(compile=True, compile_mode="default"))
    off = TrainingManager.job_record_fields(_job(compile=False))
    assert on["compile_mode"] == "default"
    assert off["compile_mode"] == ""


def test_the_mode_survives_the_trip_through_ray() -> None:
    job = _job(compile=True, compile_mode="max-autotune")
    d = TrainingManager.job_to_ray_dict(job, seed=0, gpu_index=0)
    restored, _, _ = TrainingManager.ray_dict_to_job(d)
    assert restored.compile_mode == "max-autotune"


def test_a_compile_failure_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    """Training eagerly would record an eager run under ``compile=True``. The
    campaign survives it: ``run_matrix`` notes the cell as failed and goes on."""

    def boom(*a: Any, **k: Any) -> nn.Module:
        raise RuntimeError("inductor exploded")

    monkeypatch.setattr(torch, "compile", boom)
    with pytest.raises(RuntimeError, match="inductor exploded"):
        TrainingManager.maybe_compile(
            nn.Linear(2, 2), _job(compile=True), torch.device("cuda")
        )


def test_the_clock_waits_for_the_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kernels still queued when training ends are training time too."""
    waited: list[torch.device] = []
    monkeypatch.setattr(torch.cuda, "synchronize", waited.append)
    TrainingManager.clock(CPU)
    assert waited == []
    TrainingManager.clock(torch.device("cuda"))
    assert waited == [torch.device("cuda")]


# ── DataLoaders ──────────────────────────────────────────────────────────────


def _dataset(n: int = 16) -> TensorDataset:
    return TensorDataset(torch.randn(n, 3), torch.randint(0, 2, (n,)))


def _loaders(n_train: int, n_val: int, **kw: Any):
    return TrainingManager.make_dataloaders(
        _dataset(n_train), _dataset(n_val), 4, 0, CPU, 42, **kw
    )


def test_dataloaders_use_the_requested_batch_size() -> None:
    train, _ = _loaders(16, 8)
    x, _ = next(iter(train))
    assert x.shape[0] == 4


def test_every_executor_drops_the_short_last_batch() -> None:
    """Every training step has the same shape: a short tail made torch.compile
    recompile with a symbolic batch, which Inductor lays out NCHW."""
    train, _ = _loaders(10, 4)
    assert len(list(train)) == 2  # 4 + 4, the 2-sample tail is dropped


def test_a_training_set_smaller_than_a_batch_keeps_it() -> None:
    train, _ = _loaders(3, 4)
    assert sum(len(x) for x, _ in train) == 3


def test_the_trained_samples_leave_out_the_dropped_tail() -> None:
    train, _ = _loaders(10, 4)
    assert TrainingManager.trained_samples(train, 10) == 8
    small, _ = _loaders(3, 4)
    assert TrainingManager.trained_samples(small, 3) == 3


def test_the_evaluation_loader_never_drops_its_tail() -> None:
    """Dropping eval samples would change the accuracy that gets reported."""
    _, val = _loaders(8, 10)
    assert sum(len(x) for x, _ in val) == 10


# ── Ray round-trip ───────────────────────────────────────────────────────────


def test_a_job_survives_the_ray_round_trip() -> None:
    """Ray hands trials across processes as plain dicts; anything lost here is
    a hyperparameter the trial silently stops using."""
    job = _job(
        lr=0.007, batch_size=32, optimizer="sgd", optimizer_kwargs=(("momentum", 0.9),)
    )
    restored, seed, gpu = TrainingManager.ray_dict_to_job(
        TrainingManager.job_to_ray_dict(job, seed=7, gpu_index=1)
    )
    assert restored == job
    assert (seed, gpu) == (7, 1)


def test_the_round_trip_keeps_optimizer_kwargs_hashable() -> None:
    """JobSpec is a frozen dataclass; a dict here would make it unhashable and
    break the bucketing that groups identical jobs."""
    job = _job(optimizer_kwargs=(("momentum", 0.9),))
    restored, _, _ = TrainingManager.ray_dict_to_job(
        TrainingManager.job_to_ray_dict(job, seed=0, gpu_index=0)
    )
    assert isinstance(restored.optimizer_kwargs, tuple)
    assert hash(restored) == hash(job)


def test_keep_last_batch_keeps_the_tail() -> None:
    train, _ = TrainingManager.make_dataloaders(
        _dataset(10), _dataset(4), 4, 0, CPU, 42, drop_last=False
    )
    assert len(list(train)) == 3  # 4 + 4 + 2


def test_the_round_trip_keeps_keep_last_batch() -> None:
    """A Ray trial that lost it would drop the tail the run asked to keep."""
    job = dataclasses.replace(_job(), drop_last=False)
    restored, _, _ = TrainingManager.ray_dict_to_job(
        TrainingManager.job_to_ray_dict(job, seed=0, gpu_index=0)
    )
    assert restored.drop_last is False
    assert TrainingManager.job_record_fields(job)["drop_last"] is False


def test_an_epoch_hook_stays_out_of_the_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pruning scheduler's validation runs between epochs: the time and the
    memory window stop before it and restart after it."""
    now = [0.0]
    steady = iter([100.0, 90.0])
    windows: list[float] = []

    def epoch(*args: object) -> None:
        now[0] += 10

    monkeypatch.setattr(TrainingManager, "clock", lambda device: now[0])
    monkeypatch.setattr(TrainingManager, "_run_one_epoch", epoch)
    monkeypatch.setattr(TrainingManager, "steady_vram_mb", lambda device: next(steady))
    monkeypatch.setattr(
        TrainingManager, "mark_warmup_done", lambda device: windows.append(now[0])
    )
    seen: list[tuple] = []

    def validate(*figures: object) -> None:
        seen.append(figures)
        now[0] += 5

    job = dataclasses.replace(_job(), epochs=3)
    model = torch.nn.Linear(2, 2)
    result = TrainingManager.train_epochs(
        job, model, DataLoader(_dataset(1)), CPU, "cpu", after_epoch=validate
    )
    assert seen == [(0, 10.0, None), (1, 20.0, 100.0), (2, 30.0, 100.0)]
    assert windows == [15.0, 30.0, 45.0]
    assert result == (30.0, 100.0)


def test_without_a_hook_the_window_opens_once(monkeypatch: pytest.MonkeyPatch) -> None:
    windows: list[int] = []
    monkeypatch.setattr(TrainingManager, "_run_one_epoch", lambda *a: None)
    monkeypatch.setattr(TrainingManager, "steady_vram_mb", lambda device: 70.0)
    monkeypatch.setattr(
        TrainingManager, "mark_warmup_done", lambda device: windows.append(1)
    )
    model = torch.nn.Linear(2, 2)
    for epochs, steady in ((3, 70.0), (1, None)):
        windows.clear()
        job = dataclasses.replace(_job(), epochs=epochs)
        _, got = TrainingManager.train_epochs(
            job, model, DataLoader(_dataset(1)), CPU, "cpu"
        )
        assert (got, windows) == (steady, [1])
