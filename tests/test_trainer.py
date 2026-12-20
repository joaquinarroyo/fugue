"""Tests for the common training path (training.trainer) on CPU.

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
from fugue.training import callbacks
from fugue.training.callbacks import Callback, clock
from fugue.training.trainer import (
    JobSpec,
    JobState,
    Loaders,
    Trainer,
    Unit,
    job_record_fields,
    make_dataloaders,
    make_optimizer,
    maybe_compile,
    trained_samples,
)


def _job(**over: Any) -> JobSpec:
    base: dict[str, Any] = dict(
        job_id="j1",
        exp_id="exp01",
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
    opt, _, _ = make_optimizer(_job(optimizer=name), model, CPU)
    assert isinstance(opt, cls)


def test_optimizer_name_is_case_insensitive() -> None:
    opt, _, _ = make_optimizer(_job(optimizer="AdamW"), nn.Linear(2, 2), CPU)
    assert isinstance(opt, torch.optim.AdamW)


def test_an_unknown_optimizer_fails_loudly() -> None:
    """Silently falling back would make an HPO sweep report results for an
    optimizer it never used."""
    with pytest.raises(ValueError, match="unknown optimizer 'lion'"):
        make_optimizer(_job(optimizer="lion"), nn.Linear(2, 2), CPU)


def test_the_learning_rate_reaches_the_optimizer() -> None:
    opt, _, _ = make_optimizer(_job(lr=0.123), nn.Linear(2, 2), CPU)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.123)


def test_optimizer_kwargs_are_forwarded() -> None:
    opt, _, _ = make_optimizer(
        _job(optimizer="sgd", optimizer_kwargs=(("momentum", 0.9),)),
        nn.Linear(2, 2),
        CPU,
    )
    assert opt.param_groups[0]["momentum"] == pytest.approx(0.9)


def test_regression_uses_mse_and_classification_cross_entropy() -> None:
    _, _, crit = make_optimizer(_job(task="regression"), nn.Linear(2, 2), CPU)
    assert isinstance(crit, nn.MSELoss)
    _, _, crit = make_optimizer(_job(task="classification"), nn.Linear(2, 2), CPU)
    assert isinstance(crit, nn.CrossEntropyLoss)


def test_language_modeling_shares_the_cross_entropy_criterion() -> None:
    _, _, crit = make_optimizer(_job(task="language_modeling"), nn.Linear(2, 2), CPU)
    assert isinstance(crit, nn.CrossEntropyLoss)


@pytest.mark.parametrize("amp", [True, False])
def test_the_amp_scaler_follows_the_job_and_not_the_device(amp: bool) -> None:
    _, scaler, _ = make_optimizer(_job(amp=amp), nn.Linear(2, 2), CPU)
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
    out = maybe_compile(nn.Linear(2, 2), job, CPU)
    assert out == ("compiled", job.compile_mode)  # type: ignore[comparison-overlap]


def test_compile_is_skipped_when_not_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "compile", lambda *a, **k: "compiled")
    model = nn.Linear(2, 2)
    assert maybe_compile(model, _job(compile=False), CPU) is model


def test_compile_uses_the_mode_the_job_carries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every strategy compiles in the job's mode, torch's default unless the run
    asked for another. The 2026 campaign compiled seq/MPS/Ray with default and
    the unified model with reduce-overhead, so the comparison measured both."""
    seen: dict[str, Any] = {}

    def spy(model: nn.Module, mode: str = "default") -> nn.Module:
        seen["mode"] = mode
        return model

    monkeypatch.setattr(torch, "compile", spy)
    cuda = torch.device("cuda")
    maybe_compile(nn.Linear(2, 2), _job(compile=True), cuda)
    assert seen["mode"] == "default"

    maybe_compile(
        nn.Linear(2, 2), _job(compile=True, compile_mode="reduce-overhead"), cuda
    )
    assert seen["mode"] == "reduce-overhead"


def test_the_recorded_mode_is_blank_when_nothing_compiled() -> None:
    """A mode next to ``compile=False`` would describe a run that never happened."""
    on = job_record_fields(_job(compile=True, compile_mode="default"))
    off = job_record_fields(_job(compile=False))
    assert on["compile_mode"] == "default"
    assert off["compile_mode"] == ""


def test_the_mode_survives_the_trip_through_ray() -> None:
    job = _job(compile=True, compile_mode="max-autotune")
    d = Unit.of(job, 0).to_dict()
    restored = Unit.from_dict(d).job
    assert restored.compile_mode == "max-autotune"


def test_a_compile_failure_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    """Training eagerly would record an eager run under ``compile=True``. The
    campaign survives it: ``run_matrix`` notes the cell as failed and goes on."""

    def boom(*a: Any, **k: Any) -> nn.Module:
        raise RuntimeError("inductor exploded")

    monkeypatch.setattr(torch, "compile", boom)
    with pytest.raises(RuntimeError, match="inductor exploded"):
        maybe_compile(nn.Linear(2, 2), _job(compile=True), torch.device("cuda"))


def test_the_clock_waits_for_the_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kernels still queued when training ends are training time too."""
    waited: list[torch.device] = []
    monkeypatch.setattr(torch.cuda, "synchronize", waited.append)
    clock(CPU)
    assert waited == []
    clock(torch.device("cuda"))
    assert waited == [torch.device("cuda")]


# ── DataLoaders ──────────────────────────────────────────────────────────────


def _dataset(n: int = 16) -> TensorDataset:
    return TensorDataset(torch.randn(n, 3), torch.randint(0, 2, (n,)))


def _loaders(n_train: int, n_val: int, **kw: Any):
    return make_dataloaders(_dataset(n_train), _dataset(n_val), 4, 0, CPU, 42, **kw)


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
    assert trained_samples(train, 10) == 8
    small, _ = _loaders(3, 4)
    assert trained_samples(small, 3) == 3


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
    unit = Unit.from_dict(Unit.of(job, 7).to_dict())
    assert unit.job == job
    assert unit.seed == 7


def test_the_round_trip_keeps_optimizer_kwargs_hashable() -> None:
    """JobSpec is a frozen dataclass; a dict here would make it unhashable and
    break the bucketing that groups identical jobs."""
    job = _job(optimizer_kwargs=(("momentum", 0.9),))
    restored = Unit.from_dict(Unit.of(job, 0).to_dict()).job
    assert isinstance(restored.optimizer_kwargs, tuple)
    assert hash(restored) == hash(job)


def test_keep_last_batch_keeps_the_tail() -> None:
    train, _ = make_dataloaders(
        _dataset(10), _dataset(4), 4, 0, CPU, 42, drop_last=False
    )
    assert len(list(train)) == 3  # 4 + 4 + 2


def test_the_round_trip_keeps_keep_last_batch() -> None:
    """A Ray trial that lost it would drop the tail the run asked to keep."""
    job = dataclasses.replace(_job(), drop_last=False)
    restored = Unit.from_dict(Unit.of(job, 0).to_dict()).job
    assert restored.drop_last is False
    assert job_record_fields(job)["drop_last"] is False


def _state(epochs: int) -> JobState:
    job = dataclasses.replace(_job(), epochs=epochs)
    loader = DataLoader(_dataset(1))
    return JobState(
        unit=Unit.of(job, 0),
        data=None,  # type: ignore[arg-type]
        model=torch.nn.Linear(2, 2),
        loaders=Loaders(train=[loader], val=[loader], train_eval=[None], sizes=[1]),
    )


def test_an_epoch_hook_stays_out_of_the_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pruning scheduler's validation runs between epochs: the time and the
    memory window stop before it and restart after it."""
    now = [0.0]
    steady = iter([100.0, 90.0])
    windows: list[float] = []

    def epoch(self: Trainer, state: JobState) -> None:
        now[0] += 10

    monkeypatch.setattr(callbacks, "clock", lambda device: now[0])
    monkeypatch.setattr(Trainer, "train_epoch", epoch)
    monkeypatch.setattr(callbacks, "steady_vram_mb", lambda device: next(steady))
    monkeypatch.setattr(
        callbacks, "mark_warmup_done", lambda device: windows.append(now[0])
    )
    seen: list[tuple] = []

    class Validate(Callback):
        def on_epoch_end(self, trainer, state, epoch):
            seen.append((epoch, trainer.clock.elapsed, trainer.vram.steady))
            now[0] += 5

    t = Trainer(callbacks=[Validate()])
    t.train_epochs(_state(3))
    assert seen == [(0, 10.0, None), (1, 20.0, 100.0), (2, 30.0, 100.0)]
    assert windows == [15.0, 30.0]
    assert (t.clock.elapsed, t.vram.steady) == (30.0, 100.0)


def test_without_a_callback_the_window_opens_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    windows: list[int] = []
    monkeypatch.setattr(Trainer, "train_epoch", lambda self, state: None)
    monkeypatch.setattr(callbacks, "steady_vram_mb", lambda device: 70.0)
    monkeypatch.setattr(callbacks, "mark_warmup_done", lambda device: windows.append(1))
    for epochs, steady, opened in ((3, 70.0, [1]), (1, None, [1])):
        windows.clear()
        t = Trainer()
        t.train_epochs(_state(epochs))
        assert (t.vram.steady, windows) == (steady, opened)


def test_without_a_callback_the_clock_reads_the_device_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only fugue's measurements: the clock opens before the first epoch and
    closes after the last, with no device synchronisation in between."""
    reads: list[int] = []

    def read(device: Any) -> float:
        reads.append(1)
        return 0.0

    monkeypatch.setattr(Trainer, "train_epoch", lambda self, state: None)
    monkeypatch.setattr(callbacks, "clock", read)
    t = Trainer()
    t.train_epochs(_state(3))
    assert len(reads) == 2


def test_the_measurements_bracket_every_other_callback() -> None:
    """The clock starts after, and stops before, every other callback: what an
    observer does on an epoch's events runs outside the time it would
    otherwise inflate."""
    order: list[str] = []

    class Spy(Callback):
        def on_epoch_begin(self, trainer, state, epoch):
            order.append("spy begin")

        def on_epoch_end(self, trainer, state, epoch):
            order.append("spy end")

    t = Trainer(callbacks=[Spy()])
    t.clock.open = lambda: order.append("clock start")  # type: ignore[method-assign]
    t.clock.close = lambda: order.append("clock stop")  # type: ignore[method-assign]
    t.notify("on_epoch_begin", _state(1), 0)
    t.notify("on_epoch_end", _state(1), 0, last=True)
    assert order == ["spy begin", "clock start", "clock stop", "spy end"]


def test_the_row_is_what_the_callbacks_measured() -> None:
    """Each callback adds its own columns: a new one needs no change to the
    trainer to reach the row."""

    class Energy(Callback):
        def fields(self):
            return {"energy_j": 5.0}

    t = Trainer(callbacks=[Energy()])
    t.clock.elapsed = 2.0
    row = t.record(_state(1), {"loss": 0.1, "acc": 1.0}, {"loss": 0.2, "acc": 0.5})
    assert row["energy_j"] == 5.0
    assert row["total_time_s"] == 2.0
    assert row["vram_steady_mb"] is None
    assert row["throughput_sps"] == 0.5


def test_the_default_steps_take_units_of_one_job() -> None:
    """A trainer that trains one job at a time says so, instead of training the
    first job of a bucket and dropping the rest."""
    jobs = (_job(job_id="a"), _job(job_id="b"))
    with pytest.raises(ValueError, match="units of one"):
        Trainer().build_models(Unit(jobs, (0, 1)), None)  # type: ignore[arg-type]


def test_the_base_trainer_overrides_nothing() -> None:
    """The common path is the reference: only a subclass departs from it."""
    assert Trainer.overridden() == []
    assert set(Trainer.STEPS) == {
        "load_data",
        "build_models",
        "compile",
        "build_loaders",
        "build_optimizer",
        "train_epoch",
        "evaluate",
    }


def test_a_callback_of_the_whole_training_does_not_pause_the_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a callback that acts at every epoch pauses the window: one that
    acts at the start and end of training leaves it as without callbacks."""
    reads: list[int] = []

    def read(device: Any) -> float:
        reads.append(1)
        return 0.0

    class Whole(Callback):
        def on_train_begin(self, trainer: Any, state: Any) -> None:
            pass

    class PerEpoch(Callback):
        def on_epoch_end(self, trainer: Any, state: Any, epoch: int) -> None:
            pass

    monkeypatch.setattr(Trainer, "train_epoch", lambda self, state: None)
    monkeypatch.setattr(callbacks, "clock", read)
    for cb, expected in ((Whole(), 2), (PerEpoch(), 6)):
        reads.clear()
        Trainer(callbacks=[cb]).train_epochs(_state(3))
        assert len(reads) == expected
