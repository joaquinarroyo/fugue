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

1. `record_steps.py` builds the optimizer through the executor's own
   `_build_bucket_optimizer`, for two members, and runs a real `step()` while
   recording every operation PyTorch dispatches.
2. It writes them as definitions in `UnifiedModel/Generated.lean`, after checking
   that each formula gives the numbers the step left in memory.
3. `Optimizer.lean` proves that each definition is the documented rule applied to
   each member on its own.

It records the two ways a bucket is optimized (one param_group per member, and one
over the whole stack), a frozen member, the branches PyTorch takes when a
hyperparameter is zero, and the first step of SGD with momentum.

## What is not proved

- **The CUDA kernels.** On a GPU the optimizer is `fused`: the step is a single
  operation with nothing to record inside. The recording is of the CPU path.
- **Rounding.** The proofs are over the real numbers.
- **That the forward and the backward keep members apart.** Here it is a
  hypothesis: each loss takes its own member's parameters.
  `tests/test_unified_training.py` checks it against isolated training.
- **That the flattening in the code is the one in `Batches.lean`.**
  `tests/test_unified_training.py` checks it.
- **The table in `record_steps.py`**, which gives each PyTorch operation its
  formula. It is checked against one recorded step per case, not proved.
- **Other configurations.** More than two members, Nesterov, dampening and AMSGrad
  were not recorded.

## Checking it

By hand: CI does not run any of this, to save its minutes. Do it after touching the
optimizer or the torch pin.

```bash
python formal/record_steps.py --check   # is Generated.lean what the optimizer runs?
python formal/record_steps.py           # if not, write it again
cd formal
lake exe cache get UnifiedModel/*.lean  # the first time: Mathlib, already compiled
lake build
```

`lake` comes with [elan](https://github.com/leanprover/elan), which installs the
version `lean-toolchain` names. The build fails on a `sorry` or on any axiom beyond
Lean's three standard ones (`UnifiedModel/Audit.lean`).
