# Proofs of the unified model's equivalence

The exact statements of the thesis' appendix on the unified model, proved in
[Lean 4](https://lean-lang.org) with [Mathlib](https://github.com/leanprover-community/mathlib4).
For the optimizer, the proofs are about what fugue runs and not about a formula
copied by hand.

| Appendix | File | Main theorems |
|---|---|---|
| `lem:apx:sep`, `cor:apx:onebackward` | `Separability.lean` | `separability`, `one_backward` |
| `lem:apx:pointwise` | `Optimizer.lean`, `Separability.lean` | `sgdMembers_eq`, `adamShared_eq`, …; `trainStacked_eq_trainAlone` |
| `prop:apx:sumavg` | `SumVersusMean.lean` | `sgd_mean_is_lower_rate`, `adam_mean_is_larger_eps`, `adamw_mean_eq_sum`, … |
| `prop:apx:idx` | `Batches.lean` | `flatten_position`, `position_bijective`, `fused_loss` |
| `prop:apx:freeze` | `Freezing.lean`, `Optimizer.lean` | `sgd_momentum_limit`, `adam_step_ne_zero`, `adamwFrozen_eq`, `adamw_frozen`, … |
| `prop:apx:drop` | `Batches.lean` | `dropped`, `dropped_fraction` |

## How the optimizer gets into Lean

1. `record_steps.py` trains two members through `UnifiedTrainer.run`, with the harness
   the tests use (`tests/unified_run.py`), and records one `step()` of that run. On a GPU
   a step is one call per param_group to a fused kernel; PyTorch has the same calls on the
   CPU, so no GPU is needed. Each call's tensors and scalars are matched to a member.
2. `cuda_kernel.py` reads what the kernel does to each coordinate from the source of the
   CUDA kernel, in the PyTorch release fugue pins.
3. The result is written as definitions in `UnifiedModel/Generated.lean`, after checking
   that each formula gives the numbers the step left in memory.
4. `Optimizer.lean` proves that each definition is the documented rule applied to each
   member on its own.

It records the two ways a bucket is optimized (one param_group per member, and one over
the whole stack), a member that finished, mixed precision, and the terms the kernels skip
when a hyperparameter is zero.

Only `Optimizer.lean` depends on what was recorded. The other files are about the rules in
`Rules.lean`, so another project can import them without fugue's `Generated.lean`.

## What is not proved

- **Rounding.** The proofs are over the real numbers.
- **That the forward and the backward keep members apart**, and that the code pairs
  predictions and labels as `Batches.lean` says. In Lean the first is a hypothesis: each
  loss takes its own member's parameters. `tests/test_unified_training.py` checks both by
  training together and alone.
- **CUDA streams, the capture of CUDA Graphs and the run of the kernels themselves**,
  which only exist on a GPU. A stream changes when an operation runs, not which one; the
  kernels' formulas come from their source. Mixed precision and `torch.compile` are not in
  Lean either, but `tests/test_unified_training.py` trains with both; on the CPU,
  compiling captures no CUDA Graph.
- **Other configurations.** More than two members, Nesterov, dampening and AMSGrad were
  not recorded.

## Checking it

By hand: CI does not run any of this, to save its minutes. Do it after touching the
optimizer or the torch pin.

```bash
python formal/record_steps.py --check   # is Generated.lean what the optimizer runs?
                                        # (downloads the kernels' source)
python formal/record_steps.py           # if not, write it again
cd formal
lake exe cache get UnifiedModel/*.lean  # the first time: Mathlib, already compiled
lake build
```

`lake` comes with [elan](https://github.com/leanprover/elan), which installs the
version `lean-toolchain` names. The build fails on a `sorry` or on any axiom beyond
Lean's three standard ones (`UnifiedModel/Audit.lean`).
