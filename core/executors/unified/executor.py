"""Framework-level training utilities: run multiple models in a single process / CUDA context.

Backend for ``UnifiedModelExecutor``.  Single execution class:

* :class:`UnifiedTrainer` — universal path for all workload types (ensemble,
  CV, HPO, multi-model).  Jobs are grouped into buckets by homogeneity key
  ``(dataset, model, batch_size, task, amp, optimizer)``; each bucket owns
  its own ``MultiModel`` and a fused optimizer.  Within a bucket, when all
  jobs share the same data split (ensemble, same-split HPO), one DataLoader
  is shared across all sub-models so each step feeds one ``(B, …)`` tensor
  instead of a stacked ``(K, B, …)`` one.  Buckets with K=1 (structurally
  unique jobs) participate in inter-bucket stream overlap via ambient CUDA
  streams.  Datasets are loaded once per unique name and shared across all
  buckets that reference the same dataset.

Performance levers (``mode="reduce-overhead"`` on ``torch.compile``,
fused/foreach optimizers, vectorised loss) are gated to unified-model call
sites only — seq / MPS / Ray comparability with the existing master CSVs
is preserved.
"""

from __future__ import annotations

import gc
import time
import uuid
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import (  # type: ignore[attr-defined]
    functional_call,
    stack_module_state,
    vmap,
)
from torch.utils.data import DataLoader

from core.executors.base import ExecutionStrategy
from core.executors.unified.stacked_optim import (
    NON_VECTORISABLE_FLAGS,
    StackedAdam,
    StackedSGD,
    _SlicedStacked,
    per_submodel_tensor,
)
from helpers.hardware import (
    HardwareInfo,
    optimize_cluster_layout,
    workers_for_concurrency,
)
from helpers.optimizers import get_optimizer
from helpers.registries import Registries
from helpers.splitting import Splitter
from helpers.tasks import get_task
from helpers.training import JobSpec, TrainingManager
from helpers.utils import Utils


@dataclass(frozen=True)
class UnifiedModelFeatures:
    """Ablation flags for the unified-model executor.

    Each flag toggles one extension over the paper-equivalent baseline
    (Taki et al. 2024).  ``full()`` enables every extension (current
    default behaviour); ``baseline()`` disables all of them.

    * ``vectorized_fwd`` — for K > 1 homogeneous buckets, use
      ``torch.vmap`` + ``functional_call`` to dispatch a single batched
      kernel instead of K sequential Python calls.  When ``False``, falls
      back to K async CUDA-stream dispatches (original behaviour).
    * ``streams`` — per-bucket "ambient" CUDA stream in
      :class:`_BucketState` so different buckets overlap on the GPU
      (inter-bucket parallelism).  When ``vectorized_fwd`` is ``True``,
      intra-bucket stream parallelism is handled by vmap instead.
      Automatically disabled when ``compile=True``.
    * ``fused_loss`` — one fused CE/MSE kernel over ``(K*B, C)`` instead
      of K separate ``nn.CrossEntropyLoss`` / ``nn.MSELoss`` calls.  Also
      a prerequisite for ``torch.compile`` because the (K, B) shape stays
      constant as sub-models freeze, which CUDA Graph capture requires.

    Inter-bucket scheduling is fixed to **per-epoch round-robin** (paper
    baseline): bucket 1 runs one full epoch, then bucket 2, … then loop.
    A sample-normalised batch-level alternative existed in earlier
    versions but was empirically a no-op across every workload in the
    ablation sweep and was removed.

    Dataset sharing across sub-models is core to the single-process
    unified-model approach (and to the paper-equivalent baseline), so it is
    not toggleable here — both the full and baseline configurations
    reuse a single dataset instance for sub-models that read the same
    name.
    """

    vectorized_fwd: bool = True
    streams: bool = True
    fused_loss: bool = True

    @classmethod
    def full(cls) -> UnifiedModelFeatures:
        return cls()

    @classmethod
    def baseline(cls) -> UnifiedModelFeatures:
        return cls(
            vectorized_fwd=False,
            streams=False,
            fused_loss=False,
        )

    def to_csv_str(self) -> str:
        """Compact representation for the master_groups CSV column."""
        return (
            f"vf:{int(self.vectorized_fwd)},"
            f"s:{int(self.streams)},"
            f"fl:{int(self.fused_loss)}"
        )


# ---------------------------------------------------------------------------
# vmap-safe norm replacements
#
# The functorch dispatcher has a BatchRule for torch.batch_norm that
# redirects to cudnn_batch_norm regardless of the cudnn_enabled flag.  But
# torch.native_batch_norm is the ATen-native kernel (no wrapper / no
# BatchRule); calling it directly bypasses the redirect entirely and runs
# the optimised native CUDA BN kernel.
#
# Outside vmap that kernel happily takes fp16 input with fp32 weight and
# fp32 running stats (the standard AMP "mixed dtype" BN path).  Under vmap
# it does not: with batched running stats functorch's batch rule folds the
# batch dim into the channel dim and re-dispatches, and that path enforces
# a single dtype ("expected scalar type Half but found Float").  Everything
# below exists to work around that constraint without demoting the buffers.
#
# LayerNorm has no cuDNN path, so F.layer_norm inside autocast(enabled=False)
# honours Python-level dtype casts correctly.
# ---------------------------------------------------------------------------


def _native_bn(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    running_mean: torch.Tensor | None,
    running_var: torch.Tensor | None,
    training: bool,
    momentum: float,
    eps: float,
) -> torch.Tensor:
    """BatchNorm forward that keeps fp32 running stats correct under vmap.

    ``torch.native_batch_norm`` updates ``running_mean`` / ``running_var``
    **in place**.  Casting those buffers to ``x.dtype`` (the original
    approach) produced temporaries whenever x was fp16: the kernel updated
    the copy, the copy was discarded, and the running stats stayed frozen at
    their init values (0, 1) for the whole run.  Training was unaffected — BN
    uses batch statistics in train mode — but every eval-mode forward then
    normalised with (0, 1) and collapsed to chance accuracy.

    Four branches, none of which lets a *copy* of the buffers reach the
    kernel:

    * **no running stats** (``track_running_stats=False``) — nothing to
      reconcile, run in the activation dtype.
    * **dtypes already agree** — the non-AMP path, and the only branch that
      runs when x is fp32.  The kernel performs its own in-place update
      exactly as it did before this function existed.
    * **AMP + train** — call the kernel with ``running_*=None`` so it stays
      entirely in the activation dtype (no fp32 promotion of the
      activations), then apply PyTorch's own momentum update by hand to the
      real fp32 buffers, reconstructing the batch variance from the returned
      ``save_invstd``.  In-place writes on a vmap-batched buffer propagate to
      the physical tensor, which is exactly what the kernel relied on before.
    * **AMP + eval** — the kernel *reads* the fp32 buffers, so the dtype
      clash is back and the input has to be promoted.  Not on the hot path
      (the vmap path evaluates through freshly materialised sub-models).
    """
    if running_mean is None or running_var is None:
        with torch.amp.autocast("cuda", enabled=False):
            out, _, _ = torch.native_batch_norm(
                x, weight, bias, None, None, training, momentum, eps
            )
        return out

    if x.dtype == running_mean.dtype:
        with torch.amp.autocast("cuda", enabled=False):
            out, _, _ = torch.native_batch_norm(
                x,
                weight,
                bias,
                running_mean,
                running_var,
                training,
                momentum,
                eps,
            )
        return out

    if training:
        with torch.amp.autocast("cuda", enabled=False):
            out, save_mean, save_invstd = torch.native_batch_norm(
                x, weight, bias, None, None, True, momentum, eps
            )
            # Mirror native_batch_norm's own update (see the reference
            # implementation in torch._decomp.decompositions):
            #   running_mean = (1 - m) * running_mean + m * batch_mean
            #   running_var  = (1 - m) * running_var  + m * unbiased_batch_var
            # save_invstd is 1/sqrt(biased_var + eps), so the biased variance
            # is its inverse square minus eps; Bessel's correction n/(n-1)
            # then gives the unbiased variance the buffer expects.  On CUDA
            # save_* already come back fp32 (the accumulation dtype); .float()
            # is a no-op there and a safety net elsewhere — it also keeps the
            # inverse square out of fp16, where 1/invstd**2 can overflow.
            n = x.numel() // x.shape[1]
            with torch.no_grad():
                unbiased_var = (
                    save_invstd.detach().float().pow(-2).sub_(eps).mul_(n / (n - 1))
                )
                running_mean.mul_(1.0 - momentum).add_(
                    save_mean.detach().float(), alpha=momentum
                )
                running_var.mul_(1.0 - momentum).add_(unbiased_var, alpha=momentum)
        # No-op when weight/bias were already in the activation dtype (the
        # case under AMP, where MultiModel pre-casts the stacked params).
        return out.to(x.dtype)

    dt = x.dtype
    with torch.amp.autocast("cuda", enabled=False):
        out, _, _ = torch.native_batch_norm(
            x.float(),
            weight.float() if weight is not None else None,
            bias.float() if bias is not None else None,
            running_mean,
            running_var,
            False,
            momentum,
            eps,
        )
    return out.to(dt)


class _Float32BatchNormMixin(nn.modules.batchnorm._BatchNorm):
    """Shared vmap-safe forward for any ``_BatchNorm`` subclass.

    Inherits from ``_BatchNorm`` so mypy sees the attributes; concrete
    subclasses (BatchNorm1d/2d/3d) take precedence in the MRO and provide
    the dim-specific ``_check_input_dim``.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _native_bn(
            x,
            self.weight,
            self.bias,
            self.running_mean,
            self.running_var,
            self.training,
            self.momentum,
            self.eps,
        )


class Float32BatchNorm1d(_Float32BatchNormMixin, nn.BatchNorm1d):
    pass


class Float32BatchNorm2d(_Float32BatchNormMixin, nn.BatchNorm2d):
    pass


class Float32BatchNorm3d(_Float32BatchNormMixin, nn.BatchNorm3d):
    pass


class Float32LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # LayerNorm has no cuDNN path; F.layer_norm goes straight to native
        # ATen kernel which respects Python-level dtype casts.
        with torch.amp.autocast("cuda", enabled=False):
            return F.layer_norm(
                x,
                self.normalized_shape,
                self.weight,
                self.bias,
                self.eps,
            )


def _make_vmap_safe_norms(model: nn.Module) -> nn.Module:
    """Recursively replace BN/LN layers with vmap-safe float32 variants.

    BatchNorm{1,2,3}d and SyncBatchNorm all match ``_BatchNorm``; map them
    to the dim-specific subclass (SyncBN falls back to BN2d, the CNN case).
    GroupNorm and InstanceNorm are left alone — their F.* kernels respect
    Python-level dtype casts, no vmap+autocast issue.  Idempotent: already
    wrapped modules are skipped.
    """
    for name, child in list(model.named_children()):
        if isinstance(child, _Float32BatchNormMixin | Float32LayerNorm):
            continue
        new: nn.Module | None = None
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            cls: type = (
                Float32BatchNorm1d
                if isinstance(child, nn.BatchNorm1d)
                else Float32BatchNorm3d
                if isinstance(child, nn.BatchNorm3d)
                else Float32BatchNorm2d
            )
            new = cls(
                child.num_features,
                child.eps,
                child.momentum,
                child.affine,
                child.track_running_stats,
            )
            new.load_state_dict(child.state_dict())
        elif type(child) is nn.LayerNorm:
            new = Float32LayerNorm(
                child.normalized_shape,
                child.eps,
                child.elementwise_affine,
            )
            new.load_state_dict(child.state_dict())
        if new is not None:
            setattr(model, name, new)
        else:
            _make_vmap_safe_norms(child)
    return model


class MultiModel(nn.Module):
    """Stack ``N`` sub-models so they all run on the same input batch.

    For K > 1 homogeneous sub-models the forward is vectorised via
    ``torch.vmap`` + ``torch.func.functional_call``: a single batched kernel
    replaces K sequential Python dispatches.  The stacked parameters and
    buffers are registered directly on ``MultiModel`` (as
    ``nn.ParameterDict`` / named buffers) so the fused bucket-wide
    optimizer sees them through ``multi.parameters()`` without needing K
    separate param_groups.

    For K == 1 the original eager path is preserved unchanged so single-job
    buckets carry no vmap overhead.

    The per-sub-model CUDA stream path (original ``use_streams=True``
    behaviour) is only active on the K == 1 eager path; vmap replaces
    it for K > 1.

    Two forward modes:

    * :meth:`forward` — same input ``x`` for every sub-model.  Used by the
      ensemble path where the K members share data.
    * :meth:`forward_per_sub` — distinct input per sub-model, batched as
      ``xs[i]``.  Used by the homogeneous CV/HPO path where each sub-model
      owns its DataLoader but they share architecture and batch_size.

    For classification both methods return ``(n_models, batch, n_classes)``;
    for regression the trailing dim is squeezed to ``(n_models, batch)``.
    """

    # Separator used to encode param names in ParameterDict (dots are
    # forbidden as ParameterDict keys, so we replace them with this).
    _SEP = "+"

    def __init__(
        self,
        models: list[nn.Module],
        task: str,
        *,
        use_streams: bool = True,
        use_vmap: bool = True,
    ):
        super().__init__()
        self.task = task
        self._K = len(models)

        if self._K == 1 or not use_vmap:
            # Single-model or ablation-baseline path: eager dispatch with
            # optional per-sub-model CUDA streams.
            self.models = nn.ModuleList(models)
            self.use_streams = use_streams
            self._streams: list[torch.cuda.Stream] | None = None
            self._use_vmap = False
        else:
            # Vectorised path: stack parameters via torch.func so vmap can
            # batch over them.  We do NOT keep nn.ModuleList (those params
            # would be double-counted by the optimizer).
            params, buffers = stack_module_state(models)
            self._vparams = nn.ParameterDict(
                {k.replace(".", self._SEP): nn.Parameter(v) for k, v in params.items()}
            )
            # Buffers (e.g. BatchNorm running stats) are registered by name.
            # Buffer names cannot contain dots, so we use the same separator.
            self._vbuffers_keys: list[str] = []
            for k, v in buffers.items():
                safe = k.replace(".", self._SEP)
                # Unique internal name to avoid collisions with _vparams keys.
                buf_name = f"_vbuf_{safe}"
                self.register_buffer(buf_name, v)
                self._vbuffers_keys.append(k)
            # Replace norm layers in the template with vmap-safe variants:
            # autocast casts explicit weight params to fp16 at the C++ dispatch
            # level; the Float32* classes disable autocast per-op so norms
            # always receive fp32 weight regardless of outer autocast state.
            self._base = _make_vmap_safe_norms(models[0])
            self.use_streams = False  # vmap replaces stream concurrency
            self._use_vmap = True

        # cuDNN can use NHWC kernels natively when the input is channels_last,
        # avoiding the ~280 NCHW↔NHWC conversion kernels per step that the
        # profile flagged. Detect once at construction (Conv2d presence).
        self._has_conv2d = any(isinstance(m, nn.Conv2d) for m in models[0].modules())

    # ------------------------------------------------------------------
    # K == 1 helpers (original stream-based path)
    # ------------------------------------------------------------------

    def _ensure_streams(self, device: torch.device) -> None:
        if not self.use_streams:
            return
        if self._streams is not None or device.type != "cuda":
            return
        self._streams = [torch.cuda.Stream(device=device) for _ in self.models]

    def _post(self, outs: list[torch.Tensor]) -> torch.Tensor:
        if self.task == "regression":
            outs = [o.squeeze(-1) for o in outs]
        return torch.stack(outs, dim=0)

    @staticmethod
    def _wait_streams(streams: list[torch.cuda.Stream], device: torch.device) -> None:
        """Make whatever stream is current wait for ``streams`` before reading
        their outputs. Cheaper than ``torch.cuda.synchronize(device)`` because
        it does not serialise unrelated work happening on other streams (e.g.
        a different bucket's forward in the multi-bucket trainer)."""
        cur = torch.cuda.current_stream(device)
        for s in streams:
            cur.wait_stream(s)

    # ------------------------------------------------------------------
    # K > 1 vmap helpers
    # ------------------------------------------------------------------

    def _vmap_params_buffers(
        self,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        params = {k.replace(self._SEP, "."): v for k, v in self._vparams.items()}
        buffers: dict[str, torch.Tensor] = {}
        for k in self._vbuffers_keys:
            buffers[k] = getattr(self, f"_vbuf_{k.replace('.', self._SEP)}")
        return params, buffers

    def _vmap_fwd(
        self,
        p: dict[str, torch.Tensor],
        b: dict[str, torch.Tensor],
        xi: torch.Tensor,
    ) -> torch.Tensor:
        # _base uses Float32BatchNorm2d: weight.float() inside its forward
        # ensures cuDNN receives fp32 weight even when autocast injects fp16.
        return functional_call(self._base, (p, b), (xi,))

    def _post_vmap(self, out: torch.Tensor) -> torch.Tensor:
        if self.task == "regression":
            return out.squeeze(-1)
        return out

    # ------------------------------------------------------------------
    # Forward methods
    # ------------------------------------------------------------------

    @staticmethod
    def _cast_for_autocast(
        params: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Pre-cast params to autocast dtype so ops inside vmap see consistent
        dtypes across all layers.

        Autocast cannot re-cast params injected as explicit tensors via
        ``functional_call`` inside ``vmap`` (the dispatcher bug that makes
        the whole vmap+AMP path fragile).  By casting upfront we sidestep
        the per-layer dtype mismatches that bite models with Conv2d(bias=True)
        in SqueezeExcitation blocks (MobileNetV3, EfficientNet, ...).
        """
        if not torch.is_autocast_enabled():
            return params
        dt = torch.get_autocast_dtype("cuda")
        return {k: v.to(dt) if v.dtype != dt else v for k, v in params.items()}

    @staticmethod
    def _cast_input_for_autocast(x: torch.Tensor) -> torch.Tensor:
        """Match input dtype to the AMP autocast dtype so vmap'd params and
        input stay consistent across Conv2d/Linear layers with ``bias=True``.

        Autocast does not reliably propagate to ops called from inside ``vmap``,
        leaving the input in fp32 while ``_cast_for_autocast`` has already
        moved params to fp16.  Plain ResNets (Conv2d w/o bias) accidentally
        survive because cuDNN's autocast policy still kicks in for the conv
        kernel itself; models with conv-with-bias (SimpleCNN) trip the
        ``Input type (float) and bias type (Half)`` check before autocast
        gets a chance.  Casting the input upfront sidesteps the broken
        propagation; no-op when autocast is off or input already matches.
        """
        if not torch.is_autocast_enabled():
            return x
        dt = torch.get_autocast_dtype("cuda")
        return x if x.dtype == dt else x.to(dt)

    def _maybe_channels_last(self, x: torch.Tensor) -> torch.Tensor:
        if self._has_conv2d and x.is_cuda and x.dim() == 4:
            return x.contiguous(memory_format=torch.channels_last)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._use_vmap:
            params, buffers = self._vmap_params_buffers()
            params = self._cast_for_autocast(params)
            x = self._cast_input_for_autocast(x)
            x = self._maybe_channels_last(x)
            out = vmap(self._vmap_fwd, in_dims=(0, 0, None), randomness="different")(
                params, buffers, x
            )
            return self._post_vmap(out)

        device = x.device
        x = self._maybe_channels_last(x)
        self._ensure_streams(device)
        if self._streams is None:
            return self._post([m(x) for m in self.models])
        outs: list[torch.Tensor] = [None] * len(self.models)  # type: ignore[list-item]
        for i, (m, s) in enumerate(zip(self.models, self._streams)):
            with torch.cuda.stream(s):
                outs[i] = m(x)
        self._wait_streams(self._streams, device)
        return self._post(outs)

    def forward_per_sub(self, xs: torch.Tensor) -> torch.Tensor:
        """Distinct input per sub-model. ``xs`` shape: ``(n_models, B, ...)``."""
        if self._use_vmap:
            params, buffers = self._vmap_params_buffers()
            params = self._cast_for_autocast(params)
            xs = self._cast_input_for_autocast(xs)
            # xs is 5D (K, B, C, H, W); channels_last only applies per-slice
            # under vmap, so we leave it untouched here. The slices inside
            # vmap inherit the correct stride from the stacked input.
            out = vmap(self._vmap_fwd, in_dims=(0, 0, 0), randomness="different")(
                params, buffers, xs
            )
            return self._post_vmap(out)

        device = xs.device
        self._ensure_streams(device)
        if self._streams is None:
            return self._post([m(xs[i]) for i, m in enumerate(self.models)])
        outs: list[torch.Tensor] = [None] * len(self.models)  # type: ignore[list-item]
        for i, (m, s) in enumerate(zip(self.models, self._streams)):
            with torch.cuda.stream(s):
                outs[i] = m(xs[i])
        self._wait_streams(self._streams, device)
        return self._post(outs)

    def get_sub_model_state(self, i: int) -> dict[str, torch.Tensor]:
        """Return a state_dict-compatible dict for sub-model ``i`` (vmap path).

        Used by the evaluation pass in ``UnifiedTrainer.run``.  For K == 1
        use ``self.models[0].state_dict()`` directly instead.
        """
        state: dict[str, torch.Tensor] = {}
        for k, v in self._vparams.items():
            state[k.replace(self._SEP, ".")] = v[i].detach()
        for k in self._vbuffers_keys:
            safe = k.replace(".", self._SEP)
            buf_name = f"_vbuf_{safe}"
            buf = getattr(self, buf_name)
            state[k] = buf[i].detach()
        return state


def _build_job_result(
    job: JobSpec,
    *,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    total_time_s: float,
    total_samples: int,
    env_info: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Canonical per-job benchmark result dict for the unified executor.

    Schema mirrors ``TrainingManager.train_one`` so ``ArtifactManager`` writes
    the same columns regardless of executor.  GPU stats are ``None`` because
    the unified executor only monitors at the group level.
    """
    return {
        "job_id": job.job_id,
        "exp_id": job.exp_id,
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
        "throughput_sps": (total_samples / total_time_s) if total_time_s > 0 else 0.0,
        "gpu_util_mean": None,
        "gpu_util_max": None,
        "vram_peak_mb": None,
        "energy_j": None,
        "compile": job.compile,
        "early_stopped": False,
        "epochs_run": job.epochs,
        "final_train_loss": train_metrics["loss"],
        "final_train_acc": train_metrics["acc"],
        "final_val_loss": val_metrics["loss"],
        "final_val_acc": val_metrics["acc"],
        "gpu_samples": [],
        "env": env_info,
        "seed": seed,
    }


def _setup_device(gpu_index: int) -> tuple[torch.device, str]:
    device, device_type = Utils.get_device(gpu_index)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True
    return device, device_type


def _build_stacked_optimizer(
    jobs: list[JobSpec],
    multi: MultiModel,
    name: str,
) -> torch.optim.Optimizer:
    """Optimizer over stacked params when the bucket's hyperparameters differ.

    Only reached from the vmap path when the jobs do not agree on ``lr`` or
    ``optimizer_kwargs`` -- in practice, HPO sweeping a numeric hyperparameter.
    Each such value becomes a length-K vector broadcast over the stacking
    dimension; see ``core.executors.unified.stacked_optim``.

    Flags that change the update rule rather than scale it cannot be
    vectorised, so a bucket whose jobs disagree on them is rejected outright
    rather than silently resolved to the first job's value -- which is the bug
    this whole path exists to fix.
    """
    # ``_vparams``, not ``multi.parameters()``: assigning the template module
    # to ``multi._base`` registers it as a submodule, so its UNSTACKED
    # parameters come along. Slicing those per sub-model is meaningless -- the
    # optimizer would index the template's output dimension as if it were the
    # stacking one -- and it raises IndexError outright whenever K exceeds that
    # dimension, which is any small head (an MLP regressing to one output, a
    # classifier over few classes) in a bucket of more than a couple of jobs.
    params = list(multi._vparams.values())
    device, dtype = params[0].device, params[0].dtype
    kwargs_per_job = [dict(j.optimizer_kwargs) for j in jobs]

    for flag in NON_VECTORISABLE_FLAGS:
        values = {bool(kw.get(flag, False)) for kw in kwargs_per_job}
        if len(values) > 1:
            raise ValueError(
                f"Jobs in one bucket disagree on {flag!r}, which changes the "
                "update rule and cannot be vectorised. Split the bucket by "
                f"{flag!r} (as is already done for batch_size and optimizer)."
            )

    def vec(key: str, default: float) -> torch.Tensor:
        return per_submodel_tensor(
            [float(kw.get(key, default)) for kw in kwargs_per_job], device, dtype
        )

    lr = per_submodel_tensor([float(j.lr) for j in jobs], device, dtype)

    # Which optimizers have a stacked form is declared in the registry next to
    # the per-job ones, so an optimizer cannot exist for seq/MPS/Ray and be
    # missing here — that asymmetry is how the two halves of a comparison stop
    # being the same experiment.
    builder = get_optimizer(name).stacked_builder()
    return builder(
        name=name,
        params=params,
        lr=lr,
        vec=vec,
        kwargs_per_job=kwargs_per_job,
        device=device,
        dtype=dtype,
    )


def build_stacked_sgd(*, params, lr, vec, kwargs_per_job, **_) -> torch.optim.Optimizer:
    """SGD over stacked parameters, with a per-sub-model lr/momentum/decay."""
    return StackedSGD(
        params,
        lr=lr,
        momentum=vec("momentum", 0.0),
        weight_decay=vec("weight_decay", 0.0),
        # Scalars: they change the update rule rather than scale it, and a
        # bucket that disagrees on them was rejected above.
        dampening=float(kwargs_per_job[0].get("dampening", 0.0)),
        nesterov=bool(kwargs_per_job[0].get("nesterov", False)),
    )


def build_stacked_adam(
    *, name, params, lr, vec, kwargs_per_job, device, dtype
) -> torch.optim.Optimizer:
    """Adam/AdamW over stacked parameters. torch defaults: Adam decays nothing,
    AdamW decays 1e-2, and that difference is the whole of ``decoupled``."""
    decoupled = name == "adamw"
    betas = [kw.get("betas", (0.9, 0.999)) for kw in kwargs_per_job]
    return StackedAdam(
        params,
        lr=lr,
        beta1=per_submodel_tensor([float(b[0]) for b in betas], device, dtype),
        beta2=per_submodel_tensor([float(b[1]) for b in betas], device, dtype),
        eps=vec("eps", 1e-8),
        weight_decay=vec("weight_decay", 1e-2 if decoupled else 0.0),
        decoupled=decoupled,
    )


def _build_bucket_optimizer(
    jobs: list[JobSpec],
    multi: MultiModel,
    device: torch.device,
    *,
    collapse: bool = True,
    use_fused_kernel: bool = True,
) -> torch.optim.Optimizer:
    """Build a bucket-wide optimizer with fused/foreach kernels on CUDA.

    Unified-model-only helper: avoids touching the shared
    ``TrainingManager._make_optimizer_scaler_crit`` so seq/MPS/Ray
    comparability against existing master CSVs is preserved.

    When ``multi._use_vmap`` is ``True`` (K > 1 homogeneous bucket), the
    stacked parameters live directly on ``multi`` (via ``_vparams``), so
    they are accessed through ``multi.parameters()``.  A single param_group
    is used when every job in the bucket shares its hyperparameters *and* its
    epoch budget: nothing then needs a per-sub-model knob.

    When the budgets differ, the vectorised optimizer is used instead, even
    if the hyperparameters match.  A member that runs out of epochs early is
    masked out of the loss, which zeroes its gradient — but a zero gradient
    does not stop an optimizer that carries state.  Momentum keeps applying a
    decaying velocity, Adam keeps stepping from its moving averages, and
    AdamW's decoupled weight decay does not involve the gradient at all.
    Freezing such a member needs its own ``lr``, and a single param_group over
    stacked tensors has no way to express one.

    When ``multi._use_vmap`` is ``False`` (K == 1), the original per-sub-model
    param_group layout is used:

    * ``collapse=True`` — when all jobs share ``lr`` and ``optimizer_kwargs``,
      all parameters merge into a single ``param_group``.
    * ``collapse=False`` — one ``param_group`` per sub-model; used for CV/HPO
      where per-sub-model ``lr=0`` freeze-on-finish is needed.
    """
    name = jobs[0].optimizer.lower()
    first_lr = jobs[0].lr
    first_kwargs = dict(jobs[0].optimizer_kwargs)

    use_fused = device.type == "cuda" and use_fused_kernel

    if multi._use_vmap:
        # Stacked params leave no way to give each sub-model its own
        # param_group: every tensor covers all K at once. As long as the jobs
        # in the bucket share their hyperparameters -- ensemble and CV -- a
        # single param_group with PyTorch's fused kernels is enough. When they
        # differ -- HPO sweeping lr -- they must be vectorised, or the sweep
        # silently collapses onto the first job's values.
        uniform_hparams = all(
            j.lr == first_lr and dict(j.optimizer_kwargs) == first_kwargs for j in jobs
        )
        # Differing epoch budgets mean the epoch mask can fire, which needs a
        # per-sub-model lr to freeze the finished member — see the docstring.
        uniform_epochs = len({j.epochs for j in jobs}) == 1
        if not uniform_hparams or not uniform_epochs:
            return _build_stacked_optimizer(jobs, multi, name)

        vmap_params: list[dict[str, Any]] = [
            {"params": list(multi.parameters()), "lr": first_lr, **first_kwargs}
        ]
        match name:
            case "sgd":
                return torch.optim.SGD(vmap_params, lr=first_lr, foreach=use_fused)
            case "adam":
                return torch.optim.Adam(vmap_params, lr=first_lr, fused=use_fused)
            case "adamw":
                return torch.optim.AdamW(vmap_params, lr=first_lr, fused=use_fused)
            case _:
                raise ValueError(f"Unsupported optimizer: {name}")

    models = list(multi.models)
    all_same = all(
        j.lr == first_lr and dict(j.optimizer_kwargs) == first_kwargs for j in jobs
    )
    if collapse and all_same:
        all_params: list[torch.nn.Parameter] = []
        for m in models:
            all_params.extend(m.parameters())
        param_groups: list[dict[str, Any]] = [
            {"params": all_params, "lr": first_lr, **first_kwargs}
        ]
    else:
        param_groups = [
            {"params": list(m.parameters()), "lr": j.lr, **dict(j.optimizer_kwargs)}
            for j, m in zip(jobs, models)
        ]
    # When use_fused_kernel is False we must NOT pass fused=False explicitly
    # (that disables both fused and foreach paths, slowing the step). Match
    # b0b222d by letting PyTorch pick its default (_foreach=True on CUDA).
    extra = {"fused": True} if use_fused else {}
    extra_foreach = {"foreach": True} if use_fused else {}
    match name:
        case "sgd":
            return torch.optim.SGD(param_groups, lr=first_lr, **extra_foreach)
        case "adam":
            return torch.optim.Adam(param_groups, lr=first_lr, **extra)
        case "adamw":
            return torch.optim.AdamW(param_groups, lr=first_lr, **extra)
        case _:
            raise ValueError(f"Unsupported optimizer: {name}")


def _unfused_loss(
    yp: torch.Tensor,
    Y: torch.Tensor,
    epoch_mask: torch.Tensor | None,
    task: str,
) -> torch.Tensor:
    """Paper-equivalent unfused loss: K independent CE/MSE calls summed.

    Used when ``UnifiedModelFeatures.fused_loss=False``.  ``Y`` shape:
    ``(K, B)`` for the homogeneous trainer (per-sub-model targets),
    ``(B,)`` for the ensemble trainer (shared target).  ``epoch_mask``
    is honoured only when provided and non-trivial (homogeneous path).
    """
    K = yp.shape[0]
    total = yp.new_zeros(())
    if Y.dim() == 1:
        # Ensemble path: shared target across all sub-models.
        if task == "regression":
            for i in range(K):
                total = total + F.mse_loss(yp[i], Y)
        else:
            for i in range(K):
                total = total + F.cross_entropy(yp[i], Y)
        return total
    # Homogeneous path: per-sub-model target, optional mask.
    if task == "regression":
        for i in range(K):
            li = F.mse_loss(yp[i], Y[i])
            if epoch_mask is not None:
                li = li * epoch_mask[i]
            total = total + li
    elif task == "language_modeling":
        # yp[i]: (B, seq_len, vocab_size)
        # Y: (B, seq_len) when shared_loader (multi_model), (K, B, seq_len) otherwise
        y_shared = Y.dim() == 2
        for i in range(K):
            yi = Y if y_shared else Y[i]
            li = F.cross_entropy(yp[i].reshape(-1, yp[i].shape[-1]), yi.reshape(-1))
            if epoch_mask is not None:
                li = li * epoch_mask[i]
            total = total + li
    else:
        for i in range(K):
            li = F.cross_entropy(yp[i], Y[i])
            if epoch_mask is not None:
                li = li * epoch_mask[i]
            total = total + li
    return total


def _homogeneity_key(job: JobSpec) -> tuple:
    """Structural signature: jobs that match here can share a fused forward."""
    return (
        job.dataset,
        job.model,
        job.batch_size,
        job.task,
        job.amp,
        job.optimizer,
    )


def group_by_homogeneity(jobs: list[JobSpec]) -> list[list[JobSpec]]:
    """Partition ``jobs`` into buckets that share architecture and batch shape.

    Within a bucket all jobs match on (dataset, model, batch_size, task, amp,
    optimizer) — i.e. they can be wrapped in a single ``MultiModel`` and fed a
    fused forward.  Fields that the bucket allows to differ are exactly the
    ones CV / HPO need to vary: ``split``, ``lr``, ``optimizer_kwargs``, and
    ``epochs``.

    Order is preserved: jobs go into the first bucket whose key matches,
    otherwise a new bucket is created.  This keeps deterministic ordering
    for reproducibility and avoids reshuffling job indices that downstream
    seed bookkeeping relies on.
    """
    buckets: dict[tuple, list[JobSpec]] = {}
    for job in jobs:
        k = _homogeneity_key(job)
        if k not in buckets:
            buckets[k] = []
        buckets[k].append(job)
    return list(buckets.values())


class _BucketState:
    """Per-bucket runtime state for the homogeneous trainer.

    Each bucket owns its own ``MultiModel`` (because batch shapes differ
    across buckets — that is precisely why they got split).  Iteration,
    epoch counters and finish times are kept here so the outer loop can
    advance buckets independently and check their progress.
    """

    def __init__(
        self,
        jobs: list[JobSpec],
        seeds: list[int],
        device: torch.device,
        device_type: str,
        train_ds,
        n_classes: int,
        in_shape,
        num_workers: int,
        features: UnifiedModelFeatures = UnifiedModelFeatures.full(),
        *,
        lockstep_path: bool = False,
    ):
        """``lockstep_path=True`` skips bucket-dispatcher state that the fast
        path never reads (epoch_mask, iters, ambient_stream, finish_times,
        active_count, epochs_done).  Set by ``UnifiedTrainer.run`` once it
        knows the bucket will go through ``_run_lockstep``.
        """
        ref = jobs[0]
        self.features = features
        self.lockstep_path = lockstep_path
        sub_models: list[nn.Module] = []
        loaders: list[DataLoader] = []
        val_loaders: list[DataLoader] = []
        sizes: list[int] = []
        # Shared-loader: when all jobs split the same dataset slice, one
        # DataLoader suffices — saves K× input GPU memory and K prefetch
        # queues.  Applies to ensemble (identical fold) and HPO trials that
        # vary only hyperparameters, not data splits.
        self.shared_loader: bool = all(j.split == ref.split for j in jobs)
        # Workers allocation: 1 shared loader gets the full budget;
        # K separate loaders split it (with a floor of 2 to avoid 0-worker
        # loaders that block the GPU enqueue loop). Matches b0b222d behaviour
        # where UnifiedTrainerEnsemble used `num_workers` directly and
        # UnifiedTrainerHomogeneous used `num_workers // K_total`.
        K_bucket = len(jobs)
        workers_per_loader = (
            num_workers
            if self.shared_loader
            else max(min(2, num_workers), num_workers // K_bucket)
        )
        if self.shared_loader:
            Utils.set_seed(seeds[0])
            tr, va = Splitter.make_split(train_ds, ref.split)
            if tr is None:
                tr = train_ds
            if va is None:
                va = tr
            # drop_last_train: True when the bucket dispatcher / vmap path runs
            # (needed for static shape under vectorised loss / CUDA Graph
            # capture). False for the lockstep fast-path to byte-match the
            # b0b222d UnifiedTrainerEnsemble baseline reported in figs/.
            tl, vl = TrainingManager.make_dataloaders(
                tr,
                va,
                ref.batch_size,
                workers_per_loader,
                device,
                seeds[0],
                drop_last_train=not lockstep_path,
            )
            for i, job in enumerate(jobs):
                Utils.set_seed(seeds[i])
                sub_models.append(
                    Registries.get_model(
                        job.model,
                        n_classes=n_classes,
                        in_shape=in_shape,
                        dataset=job.dataset,
                    )
                )
            n_jobs = len(jobs)
            loaders = [tl] * n_jobs
            val_loaders = [vl] * n_jobs
            sizes = [len(tr)] * n_jobs
        else:
            # K separate DataLoaders — splits differ (CV folds, varied data splits).
            for i, job in enumerate(jobs):
                Utils.set_seed(seeds[i])
                tr, va = Splitter.make_split(train_ds, job.split)
                if tr is None:
                    tr = train_ds
                if va is None:
                    va = tr
                sub_models.append(
                    Registries.get_model(
                        job.model,
                        n_classes=n_classes,
                        in_shape=in_shape,
                        dataset=job.dataset,
                    )
                )
                tl, vl = TrainingManager.make_dataloaders(
                    tr,
                    va,
                    job.batch_size,
                    workers_per_loader,
                    device,
                    seeds[i],
                    drop_last_train=True,
                )
                loaders.append(tl)
                val_loaders.append(vl)
                sizes.append(len(tr))

        # Streams are dropped when compile is on; see MultiModel docstring.
        # Also dropped when the streams ablation flag is off (paper baseline).
        use_streams = features.streams and not ref.compile
        multi = MultiModel(
            sub_models,
            task=ref.task,
            use_streams=use_streams,
            use_vmap=features.vectorized_fwd,
        ).to(device)
        # channels_last memory format experiment was a net regression on
        # ENS K=7 ResNet18 (E02: +6% vs the report) — cuDNN picks NHWC
        # kernels but the params stay NCHW, forcing K-fold reordering each
        # step. Disabled by default; can be re-enabled per bucket if a
        # future model benefits.
        self.channels_last = False
        multi.train()

        scaler = (
            torch.amp.GradScaler("cuda")
            if (ref.amp and device.type == "cuda")
            else None
        )

        K = len(jobs)
        print(
            f"  [unified_model/bucket] {ref.exp_id} K={K} compile={ref.compile} "
            f"device={device.type} use_streams={multi.use_streams} "
            f"features={features.to_csv_str()}",
            flush=True,
        )
        # Bucket-wide fused optimizer.  Collapse policy:
        #   - vmap path (K > 1): stacked params, always 1 param_group
        #   - eager + lockstep (1 shared loader, all sub-models same epochs):
        #     collapse=True → 1 param_group → 1 fused kernel per step
        #     (matches the b0b222d baseline's single param_group behaviour)
        #   - eager + async finish (CV folds / HPO with varied epochs):
        #     collapse=False → K param_groups → freeze-on-finish via lr=0
        lockstep_capable = self.shared_loader and len({j.epochs for j in jobs}) == 1
        # For the lockstep fast-path, use the same Adam/SGD default kwargs as
        # the b0b222d reference (no fused= / foreach= kernel hint).  The
        # tuned-fused kernel measurably regressed ENS K=7 by ~5%.  Other
        # paths (vmap, bucket-dispatcher) keep the fused/foreach hint.
        opt_fused = _build_bucket_optimizer(
            jobs,
            multi,
            device,
            collapse=lockstep_capable,
            use_fused_kernel=not lockstep_path,
        )

        # Compile AFTER optimizer is wired: parameters stay valid because
        # ``torch.compile`` only rewrites the dispatch path, not the params.
        # ``maybe_compile(multi, ...)`` would only compile ``multi.forward``;
        # the homogeneous trainer calls ``forward_per_sub`` so we compile
        # that method directly.  The two ``MultiModel`` forwards have
        # incompatible input shapes ((B, …) vs (K, B, …)) so we cannot
        # alias one to the other without a dispatch fork.
        if ref.compile and device.type == "cuda":
            print(
                f"  [compile] torch.compile({ref.model}.forward_per_sub, "
                f"mode=reduce-overhead) [bucket]",
                flush=True,
            )
            try:
                multi.forward_per_sub = torch.compile(  # type: ignore[method-assign]
                    multi.forward_per_sub, mode="reduce-overhead"
                )
                print(
                    f"  [compile] ok ({ref.model}.forward_per_sub)",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"  [compile] failed ({ref.model}.forward_per_sub): {exc}",
                    flush=True,
                )

        # Per-bucket "ambient" stream: forward+loss+backward+step queue here so
        # different buckets do not implicitly synchronise via the default
        # stream. Without this, two buckets' kernels serialise on launch even
        # when they could run concurrently on idle SMs.  Disabled when
        # ``ref.compile`` is on: with multiple buckets each holding its own
        # captured CUDA Graph, replays on parallel ambient streams race on
        # the CUDAGraph trees manager's internal state (manifests as an
        # async device-side assert that disappears under
        # ``CUDA_LAUNCH_BLOCKING=1``).  When compile is on we serialise on
        # the default stream and rely on graph-replay throughput rather than
        # cross-bucket stream interleaving.
        # Also gated by the streams ablation flag: without per-sub-model
        # streams there is no overlap to preserve across buckets either.
        # Skip bucket-dispatcher state when the fast lockstep path will run:
        # no inter-bucket overlap (1 bucket → ambient stream unused), no
        # iterator reset bookkeeping, no per-sub-model finish tracking, no
        # epoch_mask alloc on CUDA.  Cuts setup CUDA calls vs the full path.
        self.ambient_stream: torch.cuda.Stream | None
        self.iters: list[Any]
        self.epochs_done: list[int]
        self.finish_times: list[float | None] = [None] * K
        self.epoch_mask: torch.Tensor
        self.active_count = K
        if lockstep_path:
            self.ambient_stream = None
            self.iters = []
            self.epochs_done = []
            # epoch_mask is never read on the lockstep path; allocate a tiny
            # placeholder so the attribute exists with a consistent type.
            self.epoch_mask = torch.empty(0)
        else:
            # Per-bucket "ambient" stream: forward+loss+backward+step queue here
            # so different buckets do not implicitly synchronise via the
            # default stream.  Disabled when ``ref.compile`` is on (CUDA Graphs
            # capture conflicts).  Also gated by the streams ablation flag.
            self.ambient_stream = (
                torch.cuda.Stream(device=device)
                if (device.type == "cuda" and not ref.compile and features.streams)
                else None
            )
            self.iters = (
                [iter(loaders[0])]
                if self.shared_loader
                else [iter(tl) for tl in loaders]
            )
            self.epochs_done = [0] * K
            # Per-sub-model loss-mask: 1.0 while training, 0.0 once the
            # sub-model exhausts its epoch budget.  Combined with lr=0 freeze
            # on the corresponding param_group, finished sub-models keep
            # producing batches without their weights moving.
            self.epoch_mask = torch.ones(K, device=device)
        self.jobs = jobs
        self.seeds = seeds
        self.multi = multi
        self.loaders = loaders
        self.val_loaders = val_loaders
        self.sizes = sizes
        self.opt_fused = opt_fused
        self.scaler = scaler
        self.device_type = device_type
        # Stored for eval materialisation of vmap sub-models.
        self.n_classes = n_classes
        self.in_shape = in_shape
        self.max_epochs = [j.epochs for j in jobs]

    def fully_done(self) -> bool:
        return self.active_count == 0

    @property
    def can_run_lockstep(self) -> bool:
        """True when this bucket can use the simple for-epoch/for-batch loop:
        one shared DataLoader and all sub-models with the same epoch budget."""
        return self.shared_loader and len(set(self.max_epochs)) == 1


class UnifiedTrainer:
    """Universal bucket trainer: CV, HPO, and multi-model workloads.

    Jobs are grouped into buckets by homogeneity; each bucket owns its own
    ``MultiModel`` (K=1 for structurally unique jobs).  When more than one
    bucket is present the outer loop interleaves their batches so the GPU
    can overlap kernels: while bucket 1 awaits its backward, bucket 2's
    forward starts launching kernels on its ambient stream.  K=1 buckets
    (e.g. different architectures in multi-model experiments) participate
    in this inter-bucket overlap via their own ambient CUDA stream.

    Datasets are loaded once per unique name and shared across all buckets
    that reference the same dataset.

    Why fast within each bucket:
    * One Python dispatch per step instead of K (sub-models share one
      ``forward_per_sub`` call).
    * One vectorised loss kernel and one fused optimizer step per training
      iteration, regardless of K (see ``_vectorized_loss`` and
      ``_build_bucket_optimizer``).
    * When ``ref.compile`` is on: ``torch.compile(mode="reduce-overhead")``
      captures the per-step kernel sequence into a CUDA Graph, replacing
      per-launch CPU dispatch with graph replay.  Per-sub-model side
      streams are dropped (incompatible with cudagraphs capture; see
      ``MultiModel`` docstring) — kernel parallelism comes from graph
      replay throughput, not stream interleaving.
    * When ``ref.compile`` is off: per-sub-model side streams inside
      ``MultiModel`` keep the eager kernel-overlap path active.
    """

    @staticmethod
    def run(
        jobs: list[JobSpec],
        gpu_index: int,
        seeds: list[int],
        num_workers: int,
        features: UnifiedModelFeatures = UnifiedModelFeatures.full(),
    ) -> tuple[list[dict[str, Any]], float]:
        """Run all ``jobs`` through bucketed multi-model training.

        Returns ``(results, T_group)``: per-job result dicts (schema mirrors
        ``TrainingManager.train_one``) and total wall-clock seconds of the
        bucket dispatch (used as the group-level timing in the master CSV).
        """
        if not jobs:
            raise ValueError("No jobs to execute")
        if len(seeds) != len(jobs):
            raise ValueError(f"seeds ({len(seeds)}) != jobs ({len(jobs)})")

        base_seed = seeds[0]
        device, device_type = _setup_device(gpu_index)

        # Re-bucket inside the trainer so the dispatcher can stay simple.
        buckets = group_by_homogeneity(jobs)
        seed_for: dict[int, int] = {id(j): seeds[i] for i, j in enumerate(jobs)}

        # Per-bucket workers allocation is decided inside _BucketState based on
        # whether the bucket uses a single shared loader (ensemble) or K
        # separate loaders (CV/HPO with varied splits).

        # Load each unique dataset once; share the object across all buckets
        # that reference it (core unified-model memory advantage over MPS/Ray).
        ds_cache: dict[str, tuple] = {}
        for b in buckets:
            name = b[0].dataset
            if name not in ds_cache:
                ds, _, n_cls, ishape = Registries.get_dataset(name)
                ds_cache[name] = (ds, n_cls, ishape)

        # Decide ahead of state construction whether the (single) bucket will
        # take the lockstep fast path: shared split + uniform epoch budget.
        # The flag is passed into _BucketState so it can skip allocating
        # bucket-dispatcher state (epoch_mask, iters, ambient_stream, …).
        single_bucket = len(buckets) == 1
        lockstep_path = (
            single_bucket
            and all(j.split == buckets[0][0].split for j in buckets[0])
            and len({j.epochs for j in buckets[0]}) == 1
        )

        states: list[_BucketState] = []
        for b in buckets:
            ds, n_cls, ishape = ds_cache[b[0].dataset]
            states.append(
                _BucketState(
                    jobs=b,
                    seeds=[seed_for[id(j)] for j in b],
                    device=device,
                    device_type=device_type,
                    train_ds=ds,
                    n_classes=n_cls,
                    in_shape=ishape,
                    num_workers=num_workers,
                    features=features,
                    lockstep_path=lockstep_path,
                )
            )
        Utils.set_seed(base_seed)

        # Fast path: single bucket + shared loader + lockstep epochs. Skips the
        # bucket-dispatcher's per-step Python overhead (closures, epoch_mask,
        # try/except iterator reset) by running a plain for-epoch/for-batch
        # loop on the existing _BucketState (MultiModel + optimizer + loader).
        # Covers ensemble (E01-E06) and same-split HPO whenever they collapse
        # to one bucket.
        if single_bucket and states[0].can_run_lockstep:
            t0 = time.time()
            _run_lockstep(states[0], device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            T_group = time.time() - t0
            return _finalize(states, gpu_index, T_group, device)

        t0 = time.time()
        # Paper-equivalent per-epoch round-robin between buckets:
        # bucket 1 runs 1 epoch, bucket 2 runs 1 epoch, …, then loop
        # until every bucket has consumed its epoch budget.  Within a
        # bucket all K sub-models advance together (the unit of
        # homogeneity-fusion is the bucket).
        while any(not s.fully_done() for s in states):
            for s in states:
                if s.fully_done():
                    continue
                epoch_target = min(s.epochs_done) + 1
                while min(s.epochs_done) < epoch_target and not s.fully_done():
                    _step_bucket(s, device, t0, single_bucket)
        # All bucket ambient streams may still hold pending kernels;
        # synchronise once before eval reads weights.
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        T_group = time.time() - t0
        return _finalize(states, gpu_index, T_group, device)


def _evaluate_per_model(
    multi: MultiModel,
    loader: DataLoader,
    device: torch.device,
    task: str,
) -> list[dict[str, float]]:
    """Evaluate all K sub-models in one loader pass via the streamed forward.

    Restored from b0b222d.  Replaces K sequential ``_evaluate`` calls (K full
    loader passes) with a single pass that drives ``multi(x)`` once per batch
    and accumulates per-model losses / hits on-device, avoiding K-1 redundant
    data iterations.  For ENS K=7 on CIFAR-10 this collapses eval from ~22 s
    to ~3 s.
    """
    multi.eval()
    n = multi._K
    if task == "regression":
        ss_res = torch.zeros(n, device=device)
        y_sum = torch.zeros((), device=device)
        y_sq_sum = torch.zeros((), device=device)
        total = 0
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                yp = multi(x)
                ss_res += ((yp - y.unsqueeze(0)) ** 2).sum(dim=-1)
                y_sum += y.sum()
                y_sq_sum += (y**2).sum()
                total += x.size(0)
        ss_res_cpu = ss_res.cpu()
        mean_y = (y_sum / total).item() if total > 0 else 0.0
        ss_tot = y_sq_sum.item() - total * (mean_y**2)
        return [
            {
                "loss": (ss_res_cpu[i].item() / total) if total > 0 else 0.0,
                "acc": (1.0 - ss_res_cpu[i].item() / ss_tot) if ss_tot > 0 else 0.0,
            }
            for i in range(n)
        ]
    loss_sum = torch.zeros(n, device=device)
    correct = torch.zeros(n, dtype=torch.long, device=device)
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            yp = multi(x)
            n_, b, c = yp.shape
            loss_sum += (
                F.cross_entropy(yp.reshape(n_ * b, c), y.repeat(n_), reduction="none")
                .reshape(n_, b)
                .sum(dim=-1)
            )
            correct += (yp.argmax(dim=-1) == y.unsqueeze(0)).sum(dim=-1)
            total += b
    loss_cpu = loss_sum.cpu()
    correct_cpu = correct.cpu()
    return [
        {
            "loss": (loss_cpu[i].item() / total) if total > 0 else 0.0,
            "acc": (correct_cpu[i].item() / total) if total > 0 else 0.0,
        }
        for i in range(n)
    ]


def _finalize(
    states: list[_BucketState],
    gpu_index: int,
    T_group: float,
    device: torch.device,
) -> tuple[list[dict[str, Any]], float]:
    """Evaluate each sub-model, build per-job results, free GPU state.

    When the bucket shares a single loader across its K jobs (ENS, same-split
    HPO) and is not on the vmap path, fall back to ``_evaluate_per_model``:
    one pass evaluates all K sub-models in lockstep via MultiModel.forward,
    saving K-1 redundant loader passes.
    """
    env_info = HardwareInfo.get_env_info(gpu_index=gpu_index)
    results: list[dict[str, Any]] = []
    for s in states:
        K = len(s.jobs)
        shared_tr = K > 1 and all(s.loaders[i] is s.loaders[0] for i in range(K))
        shared_va = K > 1 and all(
            s.val_loaders[i] is s.val_loaders[0] for i in range(K)
        )
        use_fast = (
            shared_tr
            and shared_va
            and not s.multi._use_vmap
            and not getattr(s.multi, "_compiled", False)
        )
        if use_fast:
            train_metrics_list = _evaluate_per_model(
                s.multi, s.loaders[0], device, task=s.jobs[0].task
            )
            val_metrics_list = _evaluate_per_model(
                s.multi, s.val_loaders[0], device, task=s.jobs[0].task
            )
            for i, job in enumerate(s.jobs):
                _ft = s.finish_times[i]
                t_done = _ft if _ft is not None else T_group
                results.append(
                    _build_job_result(
                        job,
                        train_metrics=train_metrics_list[i],
                        val_metrics=val_metrics_list[i],
                        total_time_s=t_done,
                        total_samples=s.sizes[i] * job.epochs,
                        env_info=env_info,
                        seed=s.seeds[i],
                    )
                )
        else:
            for i, job in enumerate(s.jobs):
                _ft = s.finish_times[i]
                t_done = _ft if _ft is not None else T_group
                if s.multi._use_vmap:
                    eval_model = Registries.get_model(
                        job.model,
                        n_classes=s.n_classes,
                        in_shape=s.in_shape,
                        dataset=job.dataset,
                    ).to(device)
                    eval_model.load_state_dict(s.multi.get_sub_model_state(i))
                    eval_model.eval()
                    sub_for_eval: nn.Module = eval_model
                else:
                    sub_for_eval = s.multi.models[i]
                train_m = TrainingManager._evaluate(
                    sub_for_eval, s.loaders[i], device, task=job.task
                )
                val_m = TrainingManager._evaluate(
                    sub_for_eval, s.val_loaders[i], device, task=job.task
                )
                results.append(
                    _build_job_result(
                        job,
                        train_metrics=train_m,
                        val_metrics=val_m,
                        total_time_s=t_done,
                        total_samples=s.sizes[i] * job.epochs,
                        env_info=env_info,
                        seed=s.seeds[i],
                    )
                )
    for s in states:
        del s.multi, s.loaders, s.val_loaders, s.opt_fused
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results, T_group


def _run_lockstep(s: _BucketState, device: torch.device) -> None:
    """Fast path for single-bucket + shared_loader + lockstep epochs.

    Skips the bucket dispatcher's per-step overhead (closures, epoch_mask,
    try/except iterator reset, ambient stream context) by running a plain
    for-epoch/for-batch loop directly on the existing ``_BucketState``.
    Reuses ``MultiModel.forward`` and ``_vectorized_loss`` / ``_unfused_loss``
    (with mask=None since active_count==K for the full run by construction).
    """
    # Loop kept byte-identical to b0b222d UnifiedTrainerEnsemble.run so the
    # ENS single-bucket path reproduces the reference timings of the report.
    # Any extra abstractions (loss_fn dispatch, channels_last, multi.forward
    # direct calls) measurably regressed E02 K=7 by +5% vs the report.
    ref = s.jobs[0]
    loader = s.loaders[0]
    multi = s.multi
    opt = s.opt_fused
    scaler = s.scaler
    device_type = s.device_type
    task = ref.task

    for epoch in range(ref.epochs):
        multi.train()
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast(device_type):
                    total = _multi_loss(multi(x), y, task)
                scaler.scale(total).backward()
                scaler.step(opt)
                scaler.update()
            else:
                total = _multi_loss(multi(x), y, task)
                total.backward()
                opt.step()
        for job in s.jobs:
            print(
                f"[{job.job_id}/unified_model] epoch {epoch + 1}/{ref.epochs}",
                flush=True,
            )


def _multi_loss(yp: torch.Tensor, y: torch.Tensor, task: str) -> torch.Tensor:
    """Inline equivalent of b0b222d MultiLoss.forward — fast-path lockstep.

    yp: (K, B, C) classification or (K, B) regression.  y: (B,) — shared
    target across the K sub-models (ensemble path only).
    """
    if task == "regression":
        return ((yp - y.unsqueeze(0)) ** 2).mean(dim=-1).sum()
    n, b, c = yp.shape
    per_sample = F.cross_entropy(yp.reshape(n * b, c), y.repeat(n), reduction="none")
    return per_sample.reshape(n, b).mean(dim=-1).sum()


def _hand_off_to_stream(
    s: _BucketState,
    device: torch.device,
    single_bucket: bool,
    *tensors: torch.Tensor,
) -> None:
    """Ordena el paso de los tensores de entrada al ambient stream del bucket.

    Las copias host->device se emiten en el stream por defecto (``.to(device,
    non_blocking=True)``) pero se consumen en ``s.ambient_stream``.  Sin esto
    hay dos carreras, ambas silenciosas:

    * **Orden.** El ambient stream puede empezar el forward antes de que la
      copia asincrónica haya terminado, leyendo memoria a medio escribir.
    * **Vida útil.** El caching allocator asocia cada bloque al stream donde
      se reservó.  Al liberarse en el stream por defecto puede reutilizarlo
      para el batch siguiente mientras el ambient stream todavía lo está
      leyendo.

    El daño crece con la cantidad de trabajo concurrente, que es exactamente
    el patrón observado: LeNet intacto, ResNet-50 destruido.

    El ``wait_stream`` ordena además la escritura de ``epoch_mask`` que hace
    ``_finish_sub`` en el stream por defecto durante el fetch.
    """
    st = s.ambient_stream
    if st is None or single_bucket:
        return
    st.wait_stream(torch.cuda.current_stream(device))
    for t in tensors:
        t.record_stream(st)


def _step_bucket(
    s: _BucketState, device: torch.device, t0: float, single_bucket: bool
) -> None:
    """Advance ``s`` by one batch over all K sub-models (fixed shape).

    All K sub-models always iterate so the dispatched forward shape stays
    static — required for vectorised loss + CUDA Graph capture stability.
    Sub-models that have exhausted their epoch budget keep consuming
    batches but contribute zero to the loss (``epoch_mask[i]=0``) and have
    their param_group lr frozen at 0, so their weights do not move.

    The body runs inside ``s.ambient_stream`` so kernels of different
    buckets can overlap on the GPU instead of serialising on the default
    stream.  When ``ref.compile`` is on, ``MultiModel.use_streams`` is
    false: kernel-level overlap inside one bucket comes from CUDA Graph
    replay rather than per-sub-model side streams.
    """
    K = len(s.jobs)
    ref = s.jobs[0]

    def _finish_sub(i: int) -> None:
        s.finish_times[i] = time.time() - t0
        s.epoch_mask[i] = 0.0
        # The mask stops sub-model i contributing to the loss, so its gradient
        # becomes zero. That alone does not hold its weights still: momentum
        # keeps applying a velocity that decays only as momentum**n, Adam keeps
        # stepping from its moving averages, and AdamW's decoupled weight decay
        # shrinks the weights from p itself with no gradient involved. Every one
        # of those is scaled by lr, so zeroing it is what actually freezes the
        # member — the mask keeps the dispatched shape constant, the lr keeps
        # the weights still.
        if isinstance(s.opt_fused, _SlicedStacked):
            # Vectorised path: one param_group per sub-model inside the
            # stacked optimizer.
            s.opt_fused.freeze_sub(i)
        elif not s.multi._use_vmap:
            # Eager path with collapse=False: one param_group per sub-model.
            s.opt_fused.param_groups[i]["lr"] = 0.0
        # The remaining case — vmap over a single param_group — cannot reach
        # here: _build_bucket_optimizer only collapses to one group when every
        # member shares an epoch budget, and then no member finishes early.
        s.active_count -= 1

    if s.shared_loader:
        # One DataLoader: same batch fed to all sub-models via forward(x).
        # Saves K× input GPU memory versus the stacked (K, B, …) path.
        try:
            x, y = next(s.iters[0])
        except StopIteration:
            for i in range(K):
                if s.epoch_mask[i] > 0:
                    s.epochs_done[i] += 1
                    print(
                        f"[{s.jobs[i].job_id}/unified_model] "
                        f"epoch {s.epochs_done[i]}/{s.max_epochs[i]}",
                        flush=True,
                    )
                    if s.epochs_done[i] >= s.max_epochs[i]:
                        _finish_sub(i)
            s.iters[0] = iter(s.loaders[0])
            x, y = next(s.iters[0])
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if s.channels_last and x.dim() == 4:
            x = x.contiguous(memory_format=torch.channels_last)
        _hand_off_to_stream(s, device, single_bucket, x, y)

        def _loss_fn(yp: torch.Tensor) -> torch.Tensor:
            # Pass y directly: the loss functions detect shared targets by
            # rank and either repeat for CE or broadcast for MSE — no
            # K-replicated copy materialised in Python.
            mask = None if s.active_count == K else s.epoch_mask
            if s.features.fused_loss:
                return _vectorized_loss(yp, y, mask, ref.task)
            return _unfused_loss(yp, y, mask, ref.task)

        def _do_step() -> None:
            s.opt_fused.zero_grad(set_to_none=True)
            if s.scaler is not None:
                with torch.amp.autocast(s.device_type):
                    yp = s.multi.forward(x)
                    total = _loss_fn(yp)
                s.scaler.scale(total).backward()
                s.scaler.step(s.opt_fused)
                s.scaler.update()
            else:
                yp = s.multi.forward(x)
                total = _loss_fn(yp)
                total.backward()
                s.opt_fused.step()
    else:
        # K separate DataLoaders: distinct batch per sub-model via forward_per_sub(X).
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        for i in range(K):
            try:
                xi, yi = next(s.iters[i])
            except StopIteration:
                if s.epochs_done[i] < s.max_epochs[i]:
                    s.epochs_done[i] += 1
                    print(
                        f"[{s.jobs[i].job_id}/unified_model] "
                        f"epoch {s.epochs_done[i]}/{s.max_epochs[i]}",
                        flush=True,
                    )
                    if s.epochs_done[i] >= s.max_epochs[i]:
                        _finish_sub(i)
                s.iters[i] = iter(s.loaders[i])
                xi, yi = next(s.iters[i])
            xs.append(xi.to(device, non_blocking=True))
            ys.append(yi.to(device, non_blocking=True))

        X = torch.stack(xs, dim=0)
        Y = torch.stack(ys, dim=0)
        _hand_off_to_stream(s, device, single_bucket, X, Y)

        def _loss_fn(yp: torch.Tensor) -> torch.Tensor:
            mask = None if s.active_count == K else s.epoch_mask
            if s.features.fused_loss:
                return _vectorized_loss(yp, Y, mask, ref.task)
            return _unfused_loss(yp, Y, mask, ref.task)

        def _do_step() -> None:
            s.opt_fused.zero_grad(set_to_none=True)
            if s.scaler is not None:
                with torch.amp.autocast(s.device_type):
                    yp = s.multi.forward_per_sub(X)
                    total = _loss_fn(yp)
                s.scaler.scale(total).backward()
                s.scaler.step(s.opt_fused)
                s.scaler.update()
            else:
                yp = s.multi.forward_per_sub(X)
                total = _loss_fn(yp)
                total.backward()
                s.opt_fused.step()

    if s.ambient_stream is not None and not single_bucket:
        with torch.cuda.stream(s.ambient_stream):
            _do_step()
    else:
        _do_step()


def _vectorized_loss(
    yp: torch.Tensor,
    Y: torch.Tensor,
    epoch_mask: torch.Tensor | None,
    task: str,
) -> torch.Tensor:
    """Sum-of-mean per-sub-model loss in one fused kernel call.

    One ``cross_entropy`` over ``(K*B, C)`` for classification; one
    elementwise MSE over ``(K, B)`` for regression.

    ``Y`` may be per-sub-model — shape ``(K, B)`` for the homogeneous path
    — or shared across sub-models — shape ``(B,)`` for the ensemble path.
    The shared case fast-paths via ``y.repeat(K)`` instead of materialising
    a ``(K, B)`` copy (the bottleneck identified vs the b0b222d baseline).

    ``epoch_mask=None`` skips the per-sub-model multiply (the common case
    while all sub-models are still active).  When non-None, finished
    sub-models' contributions are zero-masked.
    """
    shared = Y.dim() < yp.dim() - 1  # heuristic: Y missing the K-dim
    if task == "regression":
        # yp: (K, B); Y: (B,) shared OR (K, B) per-sub
        diff = yp - Y.unsqueeze(0) if shared else yp - Y
        loss_per_sub = (diff * diff).mean(dim=-1)
        if epoch_mask is not None:
            loss_per_sub = loss_per_sub * epoch_mask
        return loss_per_sub.sum()
    if task == "language_modeling":
        # yp: (K, B, seq_len, vocab_size); Y: (B, seq_len) shared OR (K, B, seq_len)
        n, b, s, c = yp.shape
        y_flat = Y.reshape(b * s).repeat(n) if shared else Y.reshape(n * b * s)
        per_sample = F.cross_entropy(yp.reshape(n * b * s, c), y_flat, reduction="none")
        loss_per_sub = per_sample.reshape(n, b * s).mean(dim=-1)
        if epoch_mask is not None:
            loss_per_sub = loss_per_sub * epoch_mask
        return loss_per_sub.sum()
    # Classification: yp (K, B, C); Y (B,) shared OR (K, B) per-sub
    n, b, c = yp.shape
    y_flat = Y.repeat(n) if shared else Y.reshape(n * b)
    per_sample = F.cross_entropy(yp.reshape(n * b, c), y_flat, reduction="none")
    loss_per_sub = per_sample.reshape(n, b).mean(dim=-1)
    if epoch_mask is not None:
        loss_per_sub = loss_per_sub * epoch_mask
    return loss_per_sub.sum()


class UnifiedModelExecutor(ExecutionStrategy):
    """Framework-level executor: train multiple models in a single process / CUDA context.

    All workload types (ensemble, CV, HPO, multi-model) go through
    ``UnifiedTrainer``.  Jobs are bucketed by homogeneity key; within each
    bucket ``_BucketState`` automatically uses a single shared DataLoader when
    all jobs share the same split (ensemble, same-split HPO), and K separate
    DataLoaders otherwise (CV folds).

    When the combined VRAM of all buckets would exceed the free VRAM, buckets
    are run sequentially — same pooling pattern as ``MPSExecutor`` when
    ``eff_parallel < K``.
    """

    def __init__(self, features=None, *, max_parallel=None, num_workers=None):
        """Args:
        features: Ablation flags (``UnifiedModelFeatures``) controlling which
                  unified-model extensions are enabled.  Defaults to ``full()``
                  i.e. every extension on (current production behaviour).
        max_parallel: Sub-models trained together; the rest wait their turn.
        num_workers: DataLoader workers per bucket.
        """
        super().__init__(max_parallel=max_parallel, num_workers=num_workers)
        self._features = (
            features if features is not None else UnifiedModelFeatures.full()
        )

    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute jobs by dispatching to the ensemble or per-model path
        depending on the workload type recorded in the registry.

        Args:
            jobs: List of JobSpec instances to execute
            gpu_index: CUDA device index to use
            seed: Base random seed for reproducibility

        Returns:
            Tuple of (results list, group_metrics dict)
        """
        if not jobs:
            raise ValueError("No jobs to execute")

        # The batched kernels below have a branch per task and, until this
        # check existed, a final ``else`` that treated anything unrecognised as
        # classification: a task nobody vectorised was not refused, it was
        # scored with argmax against a cross-entropy loss. Ask up front.
        for job in jobs:
            if not get_task(job.task).vectorised:
                raise ValueError(
                    f"task {job.task!r} has no vectorised implementation, so the "
                    f"unified model cannot batch it. Run {job.job_id} under "
                    f"another executor."
                )

        K_total = len(jobs)

        # Build the execution plan: list of (sub_jobs, num_workers, trainer).
        # _BucketState detects shared-split buckets (ensemble, same-split HPO)
        # and uses a single DataLoader automatically.
        plan: list[tuple[list[JobSpec], int, Any]] = []

        buckets = group_by_homogeneity(jobs)
        sizes = [len(b) for b in buckets]
        print(f"  [unified_model] {K_total} jobs → {len(buckets)} bucket(s) {sizes}")

        # Per-bucket VRAM: each bucket may reference a different profile.
        found = [Registries.profile_for(b[0].model, b[0].dataset) for b in buckets]
        bucket_profiles = [p for p in found if p is not None]

        profiled = len(bucket_profiles) == len(buckets)

        # Without every profile there is no VRAM total to compare against the
        # card, so the fit check below cannot run. Train the lot in one go — or
        # in chunks of --max-parallel, which is the knob for walking the chunk
        # size down until it fits instead of measuring first.
        if not profiled:
            chunk = self._max_parallel or K_total
            workers = self._workers(workers_for_concurrency(1))
            print(
                f"  [WARN] No profile for this workload: training "
                f"{min(chunk, K_total)}/{K_total} sub-models at once, "
                f"without a memory check."
            )
            for i in range(0, K_total, chunk):
                plan.append((jobs[i : i + chunk], workers, UnifiedTrainer.run))
            return self._execute_subgrouped(jobs, gpu_index, seed, plan)

        if self._max_parallel is not None:
            # Profiles exist, so each chunk still gets its worker count from the
            # measured numbers; only how many sub-models share a process is
            # overridden. Chunking by job index cuts across buckets, which is
            # harmless: the trainer re-buckets whatever it is handed.
            chunk = self._max_parallel
            print(f"  [unified_model] --max-parallel={chunk}: chunking {K_total} jobs")
            for i in range(0, K_total, chunk):
                sub = jobs[i : i + chunk]
                sub_profiles = [
                    Registries.profile_for(j.model, j.dataset) or {} for j in sub
                ]
                layout_c = optimize_cluster_layout(
                    vram_mb=sum(p.get("vram_mb", 0.0) for p in sub_profiles),
                    ram_mb=max(
                        ExecutionStrategy._mps_ram(p, sub[0].compile)
                        for p in sub_profiles
                    ),
                    gpu_index=gpu_index,
                    max_jobs=1,
                )
                plan.append(
                    (sub, self._workers(layout_c["workers"]), UnifiedTrainer.run)
                )
            return self._execute_subgrouped(jobs, gpu_index, seed, plan)

        total_vram = sum(
            p["vram_mb"] * len(b) for p, b in zip(bucket_profiles, buckets)
        )
        total_ram = max(
            ExecutionStrategy._mps_ram(p, b[0].compile)
            for p, b in zip(bucket_profiles, buckets)
        )

        fits_all = ExecutionStrategy._vram_fits(total_vram, gpu_index)
        if fits_all:
            layout = optimize_cluster_layout(
                vram_mb=total_vram,
                ram_mb=total_ram,
                gpu_index=gpu_index,
                max_jobs=1,
            )
            plan.append((jobs, self._workers(layout["workers"]), UnifiedTrainer.run))
        else:
            print(
                f"  [unified_model] all buckets need {total_vram:.0f} MB "
                f"— falling back to sequential buckets"
            )
            for b, bp in zip(buckets, bucket_profiles):
                layout_b = optimize_cluster_layout(
                    vram_mb=bp["vram_mb"] * len(b),
                    ram_mb=ExecutionStrategy._mps_ram(bp, b[0].compile),
                    gpu_index=gpu_index,
                    max_jobs=1,
                )
                plan.append((b, self._workers(layout_b["workers"]), UnifiedTrainer.run))

        return self._execute_subgrouped(jobs, gpu_index, seed, plan)

    def _execute_subgrouped(
        self,
        all_jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        plan: list[tuple[list[JobSpec], int, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Run each (bucket, num_workers, trainer) tuple in ``plan`` sequentially
        and aggregate group metrics.

        Each tuple represents one structurally-coherent group of sub-models.
        Buckets share the single GPUMonitor and the single CUDA context — only
        the model/loader/optimizer state is reset between buckets.
        """
        from helpers.hardware import GPUMonitor

        group_id = f"unn_{uuid.uuid4().hex[:8]}"
        K_total = len(all_jobs)

        group_mon = GPUMonitor(interval_s=0.5, gpu_index=gpu_index)
        group_mon.start()
        t0 = time.perf_counter()

        # Bucketing reorders jobs, so a sequential seed_offset would assign
        # job j_2 a seed of seed+0 inside its bucket instead of seed+2 like
        # mp/ray do. Map each job back to its original index for reproducible
        # cross-executor comparisons.
        original_idx = {id(j): i for i, j in enumerate(all_jobs)}

        results: list[dict[str, Any]] = []
        for bucket, nw, trainer in plan:
            seeds = [seed + original_idx[id(j)] for j in bucket]
            sg_results, _ = trainer(
                bucket, gpu_index, seeds, nw, features=self._features
            )
            results.extend(sg_results)
            gc.collect()

        T_group = time.perf_counter() - t0
        group_mon.stop()
        gpu_group = group_mon.summary()

        # Group-level metrics report the largest bucket as max_parallel
        # (peak co-resident sub-models) and the workers used for it.
        biggest = max(plan, key=lambda p: len(p[0]))
        K_eff = len(biggest[0])
        num_workers = biggest[1]

        metrics = self._build_group_metrics(
            group_id,
            "unified_model",
            results,
            T_group,
            K_total,
            gpu_group,
            K_eff,
            num_workers,
            compile=all_jobs[0].compile,
        )
        # Ablation provenance: tag the group row with the feature config so
        # downstream analysis can compare full vs baseline vs single-feature
        # runs without needing the CLI flags.
        metrics["unn_features"] = self._features.to_csv_str()
        return results, metrics
