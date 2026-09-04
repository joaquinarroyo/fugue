"""What the unified-model executor lets you turn on.

Kept apart from :mod:`core.executors.unified` on purpose: that module imports
torch, ``torch.func`` and every model builder, while this one is a handful of
frozen dataclasses. The executor registry resolves an executor's declaration
by import path — so ``fugue run`` can build its parser, the campaign can
expand a sweep, and ``figs/`` can name the rungs, all without paying for the
executor itself.

:mod:`core.executors.unified` imports these names, so the executor and its
declaration still read as one thing from the outside.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from fugue.core.executors.features import Feature, FeatureSet, Rung, Sweep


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

    def for_compile(self, compiled: bool) -> UnifiedModelFeatures:
        """This set as the executor will actually run it, given ``--compile``.

        Streams and CUDA Graph capture are mutually exclusive, so the bucket
        forces the ambient stream off whenever the run compiles. Nothing
        normalised the *features object* to match, and it is the object the
        signature is read back from — so a compiled production run recorded
        ``s:1`` while executing exactly the ablation's D+FL rung, which records
        ``s:0``. Two signatures for one behaviour, and ``--resume`` looks for
        the string.
        """
        return replace(self, streams=self.streams and not compiled)

    def to_csv_str(self) -> str:
        """Compact representation for the master_groups CSV column.

        Deferred to ``FEATURES`` so the tokens and the format exist once: this
        string is a data key — every recorded run is filtered by it, and the
        campaign matches it to decide what ``--resume`` still owes.
        """
        return FEATURES.csv_str(self)


# ── This executor's command line ─────────────────────────────────────────────

#: The ablation ladder, in the order the study walks it. Two mutually
#: exclusive branches after B — streams and compile cannot be combined, since
#: CUDA Graph capture disables ambient streams — with fused_loss as the
#: terminal step of each. It lives here, next to the features it toggles,
#: rather than in the campaign that spawns the cells: what the rungs are is
#: this executor's knowledge, that a sweep is one cell per rung is not.
#: ``figs/studies/ablation.py`` reads the same six signatures back out of the CSV.
ABLATION = Sweep(
    name="ablation",
    help="the six unified-model extension configs, one run each",
    # `short` is what the figures and the ablation table print: the step this
    # rung adds, read under the branch it extends, which is why two of them are
    # "fl". They used to be a list in `figs/studies/ablation.py`, matched to
    # these by position.
    rungs=(
        Rung("A: baseline (paper-equivalent)", False, (), short="Baseline"),
        Rung("B: +vmap", False, ("vectorized_fwd",), short="Vmap"),
        Rung("C: +streams", False, ("vectorized_fwd", "streams"), short="Streams"),
        Rung(
            "C+FL: +streams +fused_loss",
            False,
            ("vectorized_fwd", "streams", "fused_loss"),
            short="fl",
        ),
        Rung("D: +compile", True, ("vectorized_fwd",), short="Compile"),
        Rung(
            "D+FL: +compile +fused_loss",
            True,
            ("vectorized_fwd", "fused_loss"),
            short="fl",
        ),
    ),
)

#: What ``fugue run`` offers for this executor. Generic code walks it without
#: naming a single one of these features.
FEATURES = FeatureSet(
    features=(
        Feature(
            name="vectorized_fwd",
            flag="--enable-vectorized-fwd",
            key="vf",
            help="vectorized forward via torch.vmap: one batched kernel for "
            "K>1 buckets (default: on, off with --unified-model-baseline)",
        ),
        Feature(
            name="streams",
            flag="--enable-streams",
            key="s",
            help="per-bucket ambient CUDA streams for inter-bucket parallelism "
            "(default: on, off with --unified-model-baseline)",
        ),
        Feature(
            name="fused_loss",
            flag="--enable-fused-loss",
            key="fl",
            help="single fused CE/MSE kernel over (K*B, C) "
            "(default: on, off with --unified-model-baseline)",
        ),
    ),
    baseline_flag="--unified-model-baseline",
    baseline_help=(
        "Disable every unified-model extension (paper-equivalent baseline). "
        "Individual --enable-* flags can re-activate features one by one."
    ),
    sweeps=(ABLATION,),
    # The class itself: this module is already imported by the time anyone
    # reads FEATURES, so naming it by path would only add a string to keep
    # correct through a rename.
    build_target=UnifiedModelFeatures,
)
