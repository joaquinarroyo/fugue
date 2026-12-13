"""Core training logic for benchmark experiments."""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any, cast

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from fugue.helpers.compiling import DEFAULT_COMPILE_MODE, recorded_compile_mode
from fugue.helpers.hardware import GPUMonitor, HardwareInfo, process_vram_mb
from fugue.helpers.optimizers import build_optimizer
from fugue.helpers.registries import Registries
from fugue.helpers.splitting import SplitSpec, Splitter
from fugue.helpers.tasks import get_task
from fugue.helpers.utils import Utils


def _nvml_index(device: torch.device) -> int:
    """NVML's index for ``device``, which CUDA_VISIBLE_DEVICES can renumber."""
    try:
        return int(torch.cuda._get_nvml_device_index(device))
    except Exception:
        return device.index or 0


@dataclass(frozen=True)
class JobSpec:
    """Specification for a single training job."""

    job_id: str  # e.g., "E03_fold2" or "E05_trial5"
    exp_id: str  # e.g., "E03"
    dataset: str
    model: str
    batch_size: int
    epochs: int
    lr: float
    split: SplitSpec
    amp: bool = True
    optimizer: str = "adamw"
    optimizer_kwargs: tuple = ()
    task: str = "classification"
    compile: bool = False
    #: Forwarded to ``torch.compile`` when ``compile`` is on, by every executor.
    #: Recorded in the results so runs compiled differently are not mixed.
    compile_mode: str = DEFAULT_COMPILE_MODE
    #: Whether the training loader drops its short last batch (see
    #: ``TrainingManager.make_dataloaders``). Set once per run, the same for
    #: every executor; ``--keep-last-batch`` turns it off.
    drop_last: bool = True
    #: Max L2 norm of the gradient, clipped before each optimizer step; None
    #: leaves it alone. Only a recipe that needs it sets it (E17's transformer:
    #: SGD at lr 5.0 diverges without it).
    grad_clip: float | None = None
    #: What the workload that built this job wants recorded about it, as pairs
    #: rather than a dict: this dataclass is frozen and travels to spawned
    #: processes and Ray actors, the same reason ``optimizer_kwargs`` is a
    #: tuple. Keys a workload declares in its ``records`` become columns of
    #: master_individual.csv; the rest ride along for whoever reads the job.
    extra: tuple[tuple[str, Any], ...] = ()


class TrainingManager:
    """Static utilities for single-job training and DataLoader construction."""

    @staticmethod
    def _evaluate(
        model: nn.Module,
        loader: DataLoader,
        device: torch.device,
        task: str = "classification",
        amp: bool = False,
    ) -> dict[str, float]:
        """Evaluate the model on a loader: ``{"loss", "acc"}``.

        What "acc" means is the task's business — a hit rate, an R², a token
        accuracy — and so is the loop that computes it, since a streaming R²
        cannot be expressed as a per-batch average. See ``helpers.tasks``.
        """
        # Evaluated eager, in every executor. A model compiled with
        # reduce-overhead re-captures CUDA graphs for the eval-mode, no-grad
        # forward, and that capture ran inside the group's clock for seq, mp
        # and Ray but not for the unified model, which evaluates eager. What is
        # measured is training, not how fast each executor gets its eval
        # graphs.
        model = getattr(model, "_orig_mod", model)
        model.eval()
        with TrainingManager.eval_context(device, amp):
            return get_task(task).evaluate(model, loader, device)

    @staticmethod
    def clock(device: torch.device) -> float:
        """The time once the device has finished what was queued on it.

        CUDA calls return before their kernels run, so a clock read straight
        after the last step misses whatever is still in the queue. Every
        executor times training with this one, at both ends.
        """
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    @staticmethod
    def mark_warmup_done(device: torch.device) -> None:
        """Start the steady-state memory window: called after the first epoch.

        The first steps carry cuDNN's algorithm search (cudnn.benchmark), whose
        workspace PyTorch sizes from whatever device memory is free at that
        moment and releases afterwards (Conv_v8.cpp, get_available_workspace;
        conv_benchmark_empty_cache): it says how much memory happened to be
        free, not how much training needs, and it shrinks when memory is
        tight. Every executor resets the peak here, so ``vram_steady_mb``
        measures the same thing for all of them. Only the search is left out:
        the CUDA context and the rest of what the process holds outside the
        allocator stay in (see :meth:`steady_vram_mb`).
        """
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    @staticmethod
    def steady_vram_mb(device: torch.device) -> float | None:
        """The process's device memory at its peak since :meth:`mark_warmup_done`, in MiB.

        Two parts. What PyTorch's caching allocator reserved at its peak --
        reserved, not allocated, since its blocks are what the device must
        hold. And what the process holds outside the allocator: the CUDA
        context, the kernels loaded into it, cuBLAS's and cuDNN's handles. That
        second part is a cost of the process itself, paid once per process, so
        it is what separates a strategy with one process per job from one with
        a single process for the group. NVML reports the process's whole
        footprint; subtracting what the allocator holds right now leaves it. By
        the end of training every kernel the steps use is loaded, so it no
        longer grows. Read before evaluating; None when NVML does not list the
        process, rather than a figure without the context.
        """
        if device.type != "cuda":
            return None
        held = process_vram_mb(_nvml_index(device), os.getpid())
        if held is None:
            return None
        outside = max(0.0, held - torch.cuda.memory_reserved(device) / 2**20)
        return torch.cuda.max_memory_reserved(device) / 2**20 + outside

    @staticmethod
    @contextlib.contextmanager
    def eval_context(device: torch.device, amp: bool) -> Iterator[None]:
        """How every executor evaluates: in the job's precision, without
        searching convolution algorithms.

        A job trained under AMP is evaluated under the same autocast, as timm,
        Lightning and the Hugging Face Trainer do; losses still reduce in fp32
        (autocast's policy for them). And cudnn.benchmark is off: evaluation
        runs once, so timing algorithms for its shapes never pays back, and the
        search reserves workspace. Evaluating in fp32 with the search on made
        cuDNN reserve ~5 GB for the unified model's stacked grouped
        convolutions (T4, E01), reported as the group's peak VRAM.
        """
        cudnn = torch.backends.cudnn
        with (
            cudnn.flags(
                enabled=cudnn.enabled,
                benchmark=False,
                deterministic=cudnn.deterministic,
                allow_tf32=cudnn.allow_tf32,
            ),
            torch.amp.autocast(device.type, enabled=amp),
        ):
            yield

    @staticmethod
    def make_scaler(job: JobSpec, device: torch.device) -> torch.amp.GradScaler | None:
        """The loss scaler of a job trained under AMP, on whichever device it runs."""
        return torch.amp.GradScaler(device.type) if job.amp else None

    @staticmethod
    def _make_optimizer_scaler_crit(
        job: JobSpec,
        model: nn.Module,
        device: torch.device,
    ) -> tuple[optim.Optimizer, torch.amp.GradScaler | None, nn.Module]:
        """Build optimizer, AMP scaler, and loss criterion from a JobSpec."""
        opt = build_optimizer(
            job.optimizer, model.parameters(), lr=job.lr, **dict(job.optimizer_kwargs)
        )
        scaler = TrainingManager.make_scaler(job, device)
        crit: nn.Module = get_task(job.task).criterion()
        return opt, scaler, crit

    @staticmethod
    def _run_one_epoch(
        model: nn.Module,
        train_loader: DataLoader,
        opt: optim.Optimizer,
        scaler: torch.amp.GradScaler | None,
        crit: nn.Module,
        device: torch.device,
        device_type: str,
        job: JobSpec,
    ) -> None:
        """Run one training epoch (forward + backward + optimizer step)."""
        model.train()
        # How the output has to be shaped before the loss is a property of the
        # task, not of this loop: regression squeezes the last dim, language
        # modelling flattens (B, S, V) into tokens, classification does nothing.
        prepare = get_task(job.task).prepare
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast(device_type):
                    loss = crit(*prepare(model(x), y))
                scaler.scale(loss).backward()
                if job.grad_clip is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), job.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss = crit(*prepare(model(x), y))
                loss.backward()
                if job.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), job.grad_clip)
                opt.step()

    @staticmethod
    def train_epochs(
        job: JobSpec,
        model: nn.Module,
        train_loader: DataLoader,
        device: torch.device,
        device_type: str,
        after_epoch: Callable[[int, float, float | None], None] | None = None,
    ) -> tuple[float, float | None]:
        """Train every epoch: ``(total_time_s, steady_vram_mb)``.

        The one loop of the executors that train a job at a time.

        ``after_epoch(epoch, total_time_s, steady_vram_mb)`` runs after each
        epoch with the figures so far, outside both measurements: a pruning
        scheduler's validation is its input, not the workload. The clock stops
        before it and restarts after it, and so does the memory window (see
        :meth:`mark_warmup_done`), which is therefore read once per epoch.
        """
        opt, scaler, crit = TrainingManager._make_optimizer_scaler_crit(
            job, model, device
        )
        elapsed = 0.0
        steady: float | None = None
        t0 = TrainingManager.clock(device)
        for epoch in range(job.epochs):
            TrainingManager._run_one_epoch(
                model, train_loader, opt, scaler, crit, device, device_type, job
            )
            last = epoch == job.epochs - 1
            if after_epoch is not None or last:
                elapsed += TrainingManager.clock(device) - t0
                # One epoch has no steady state to measure: blank, as for
                # every executor.
                now = TrainingManager.steady_vram_mb(device) if epoch > 0 else None
                if now is not None:
                    steady = now if steady is None else max(steady, now)
            print(f"[{job.job_id}] epoch {epoch + 1}/{job.epochs}", flush=True)
            if after_epoch is not None:
                after_epoch(epoch, elapsed, steady)
                TrainingManager.mark_warmup_done(device)
                t0 = TrainingManager.clock(device)
            elif epoch == 0:
                TrainingManager.mark_warmup_done(device)
        return elapsed, steady

    @staticmethod
    def _run_training_loop(
        job: JobSpec,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        device_type: str,
        on_training_end: Callable[[], None] | None = None,
        train_eval_loader: DataLoader | None = None,
    ) -> tuple[float, dict, dict, float | None]:
        """Train and then evaluate once: (total_time_s, train_metrics,
        val_metrics, steady_vram_mb), the last measured after the first epoch
        and before evaluating (see :meth:`mark_warmup_done`).

        ``on_training_end`` fires the instant the clock stops and before the two
        evaluation passes, so a caller sampling the device can close the same
        window it is about to pair with ``total_time_s``. Without it the GPU
        monitor kept running through a full pass over the train set and one over
        the val set, and the energy, utilisation and peak VRAM it reported
        covered a strictly longer interval than the time beside them: one E02
        job recorded 65.2 s and 4514.7 J, i.e. 69.2 W, against 63.4 W for the
        same group measured over its own wall clock.
        """
        total_time_s, steady_vram_mb = TrainingManager.train_epochs(
            job, model, train_loader, device, device_type
        )
        if on_training_end is not None:
            on_training_end()
        # Training metrics over the training samples through the test-time
        # transforms (see Splitter.resolve), not over the shuffled, augmented
        # loader the model trained from.
        train_metrics = TrainingManager._evaluate(
            model, train_eval_loader or train_loader, device, task=job.task, amp=job.amp
        )
        val_metrics = TrainingManager._evaluate(
            model, val_loader, device, task=job.task, amp=job.amp
        )
        return total_time_s, train_metrics, val_metrics, steady_vram_mb

    @staticmethod
    def job_record_fields(job: JobSpec) -> dict[str, Any]:
        """The per-job result fields that come from the job, not from training.

        Which slice of the data it trained on, how it was compiled, and what
        the workload attached to it. Part of :meth:`job_result`.
        """
        return {
            "split_id": job.split.split_id,
            "train_frac": job.split.train_frac,
            "compile_mode": recorded_compile_mode(job.compile, job.compile_mode),
            "drop_last": job.drop_last,
            "extra": dict(job.extra),
        }

    @staticmethod
    def job_result(
        job: JobSpec,
        *,
        seed: int,
        pid: int | None,
        total_time_s: float,
        total_samples: int,
        train_metrics: Mapping[str, float | None],
        val_metrics: Mapping[str, float | None],
        vram_steady_mb: float | None,
        env: dict[str, Any],
        epochs_run: int | None = None,
        gpu: Mapping[str, Any] | None = None,
        gpu_samples: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """One job's result, the dict ``ArtifactManager`` writes as its row.

        Built here for every executor: four copies of it existed, and the one
        that forgot a field wrote a blank column with no error anywhere.

        Args:
            pid: the process that trained the job.
            epochs_run: epochs trained, when a scheduler may have stopped it.
            gpu: this job's own GPU metrics. Left out by an executor that
                samples the device for the whole group, where they are None
                rather than a plausible-looking zero.
        """
        gpu = gpu or {}
        epochs_run = job.epochs if epochs_run is None else epochs_run
        return {
            "job_id": job.job_id,
            "exp_id": job.exp_id,
            "pid": pid,
            "config": {
                "dataset": job.dataset,
                "model": job.model,
                "batch_size": job.batch_size,
                "epochs": job.epochs,
                "lr": job.lr,
                "amp": job.amp,
            },
            "total_time_s": total_time_s,
            "total_samples": total_samples,
            "throughput_sps": total_samples / total_time_s if total_time_s > 0 else 0.0,
            "gpu_util_mean": gpu.get("gpu_util_mean"),
            "gpu_util_max": gpu.get("gpu_util_max"),
            "vram_peak_mb": gpu.get("vram_peak_mb"),
            "vram_steady_mb": vram_steady_mb,
            "energy_j": gpu.get("energy_j"),
            "compile": job.compile,
            "early_stopped": epochs_run < job.epochs,
            "epochs_run": epochs_run,
            "final_train_loss": train_metrics.get("loss"),
            "final_train_acc": train_metrics.get("acc"),
            "final_val_loss": val_metrics.get("loss"),
            "final_val_acc": val_metrics.get("acc"),
            "gpu_samples": gpu_samples or [],
            "env": env,
            "seed": seed,
            **TrainingManager.job_record_fields(job),
        }

    @staticmethod
    def job_to_ray_dict(job: JobSpec, seed: int, gpu_index: int) -> dict:
        """Serialize a JobSpec to a picklable dict for Ray tasks or Tune."""
        return {**asdict(job), "seed": seed, "gpu_index": gpu_index}

    @staticmethod
    def ray_dict_to_job(d: dict) -> tuple[JobSpec, int, int]:
        """Deserialize a dict back to a (JobSpec, seed, gpu_index) tuple."""

        def pairs(value: Iterable) -> tuple:
            # Tuples again if a trip through JSON made them lists: the job
            # has to stay hashable.
            return tuple(tuple(pair) for pair in value)

        known = {f.name: d[f.name] for f in fields(JobSpec) if f.name in d}
        known["split"] = SplitSpec(**d["split"])
        known["optimizer_kwargs"] = pairs(d.get("optimizer_kwargs", ()))
        known["extra"] = pairs(d.get("extra", ()))
        return JobSpec(**known), d["seed"], d["gpu_index"]

    @staticmethod
    def make_dataloaders(
        train_subset,
        val_subset,
        batch_size: int,
        num_workers: int,
        device: torch.device,
        seed: int,
        drop_last: bool = True,
    ) -> tuple[DataLoader, DataLoader]:
        """Create train and val DataLoaders with standard benchmark settings.

        By default (``drop_last``, the job's) the training loader drops the
        short last batch, for every executor:
        every step then has the same shape. Kept, it made torch.compile
        recompile at the end of the first epoch with the batch dimension
        symbolic, and Inductor lays out a graph with dynamic shapes NCHW
        (pytorch#102670): a dense model compiled channels_last trained NCHW
        from its second epoch on, while the unified model, whose vmap graphs
        stay static, did not. Shuffled every epoch, the samples dropped are
        different each time. A training set smaller than one batch keeps its
        only batch.
        """
        use_pin = device.type == "cuda"
        mp_ctx = "fork" if num_workers > 0 else None
        w_init_fn = Utils.make_worker_init_fn(seed)
        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            # The order of the batches is the job's, from its own seed, in
            # every executor -- not whatever the global RNG holds by the time
            # the loader is first iterated, which differs by executor.
            generator=torch.Generator().manual_seed(seed),
            num_workers=num_workers,
            pin_memory=use_pin,
            persistent_workers=(num_workers > 0),
            worker_init_fn=w_init_fn,
            multiprocessing_context=mp_ctx,
            drop_last=drop_last and len(train_subset) >= batch_size,
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin,
            persistent_workers=(num_workers > 0),
            worker_init_fn=w_init_fn,
            multiprocessing_context=mp_ctx,
        )
        return train_loader, val_loader

    @staticmethod
    def trained_samples(loader: DataLoader, dataset_size: int) -> int:
        """How many samples an epoch of *loader* trains on.

        Not ``len(dataset)``: the training loader drops its short last batch
        (see :meth:`make_dataloaders`), and counting the dataset would credit
        every executor with samples it never saw.
        """
        if loader.drop_last:
            return len(loader) * (loader.batch_size or 0)
        return dataset_size

    @staticmethod
    def make_eval_loader(
        dataset, batch_size: int, num_workers: int, device: torch.device, seed: int
    ) -> DataLoader:
        """A loader for one evaluation pass: in order, every sample, no shuffle.

        Used for the training metrics, which were read from the training
        loader itself -- shuffled, augmented and, in the unified model, with
        ``drop_last``. Not persistent: it is iterated once.
        """
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
            worker_init_fn=Utils.make_worker_init_fn(seed),
            multiprocessing_context="fork" if num_workers > 0 else None,
        )

    @staticmethod
    def maybe_compile(
        model: nn.Module,
        job: JobSpec,
        device: torch.device,
    ) -> nn.Module:
        """Apply torch.compile in ``job.compile_mode`` if requested.

        The mode comes from the job, not from the caller: every executor
        compiles the same way, so a comparison between them is a comparison
        between strategies.

        A failure is raised: the job's row says ``compile=True``, and training
        it eagerly would record a measurement of something else. A campaign
        survives it, since ``campaign.run_matrix`` moves on to the next cell.
        """
        if not job.compile:
            return model
        mode = job.compile_mode
        print(
            f"  [compile] torch.compile({job.model}, mode={mode}) [{job.job_id}]",
            flush=True,
        )
        model = cast(nn.Module, torch.compile(model, mode=mode))
        print(f"  [compile] ok ({job.model}) [{job.job_id}]", flush=True)
        return model

    @staticmethod
    def train_one(
        job: JobSpec,
        gpu_index: int = 0,
        seed: int = 42,
        num_workers: int | None = None,
        monitor_gpu: bool = True,
    ) -> dict[str, Any]:
        """
        Train one job and return comprehensive benchmark metrics.

        Args:
            job: JobSpec containing training configuration
            gpu_index: CUDA device index to use
            seed: Random seed for reproducibility
            num_workers: Number of DataLoader workers (None for auto-detect)
            monitor_gpu: Whether to run per-job GPU monitoring (True for sequential, False for parallel)

        Returns:
            Dictionary containing job_id, config, timing, throughput, GPU metrics, and validation results
        """
        # An MPS child is a fresh interpreter: the mode the CLI chose reaches it
        # only through the environment. A no-op in the launching process.
        Registries.use_gpu(gpu_index)
        Utils.apply_inherited_determinism()
        Utils.set_seed(seed)
        device, device_type = Utils.get_device(gpu_index)

        if device.type == "cuda":
            torch.cuda.empty_cache()
        # Benchmark mode unless this run asked for determinism, which
        # Utils.set_seed has already recorded in cudnn.deterministic:
        # assigning True unconditionally made the request a no-op.
        torch.backends.cudnn.benchmark = not torch.backends.cudnn.deterministic

        # num_workers priority: direct param > auto-detect
        if num_workers is None:
            num_workers = os.cpu_count() or 0

        # Get dataset
        train_ds, test_ds, n_classes, in_shape = Registries.get_dataset(job.dataset)

        # Apply split (CV / holdout / fixed): under "fixed", the dataset's test.
        train_subset, val_subset, train_eval = Splitter.resolve(
            train_ds, test_ds, job.split
        )

        # Create model
        model: nn.Module = Registries.get_model(
            job.model, n_classes=n_classes, in_shape=in_shape, dataset=job.dataset
        ).to(device)
        model = TrainingManager.maybe_compile(model, job, device)

        train_loader, val_loader = TrainingManager.make_dataloaders(
            train_subset,
            val_subset,
            job.batch_size,
            num_workers,
            device,
            seed,
            drop_last=job.drop_last,
        )

        # GPU Monitor (only in sequential mode; parallel uses group-level monitor)
        gpu_mon = None
        if monitor_gpu:
            gpu_mon = GPUMonitor(gpu_index=gpu_index)
            gpu_mon.start()

        train_size = TrainingManager.trained_samples(train_loader, len(train_subset))
        (
            total_time_s,
            train_metrics,
            val_metrics,
            steady_vram_mb,
        ) = TrainingManager._run_training_loop(
            job,
            model,
            train_loader,
            val_loader,
            device,
            device_type,
            on_training_end=gpu_mon.stop if gpu_mon is not None else None,
            train_eval_loader=TrainingManager.make_eval_loader(
                train_eval, job.batch_size, num_workers, device, seed
            ),
        )

        result = TrainingManager.job_result(
            job,
            seed=seed,
            pid=os.getpid(),
            total_time_s=total_time_s,
            total_samples=train_size * job.epochs,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            vram_steady_mb=steady_vram_mb,
            env=HardwareInfo.get_env_info(gpu_index=gpu_index),
            gpu=gpu_mon.summary() if gpu_mon is not None else None,
            gpu_samples=gpu_mon.samples if gpu_mon is not None else None,
        )

        # Free GPU memory (helps sequential mode between jobs;
        # in multiprocess mode the process exits immediately after)
        del train_loader, val_loader, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return result
