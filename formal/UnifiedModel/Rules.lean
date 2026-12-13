module

public import Mathlib.Analysis.Real.Sqrt

/-!
# The optimizer rules, as the PyTorch documentation states them

One coordinate of one model. A state is the parameter followed by the optimizer's
buffers, which start at zero; `g` is the gradient of that coordinate and `t` the step, counted from 1.
These are the rules an isolated model follows; `Optimizer.lean` proves that the
recorded steps of the unified model are the same ones.
-/

@[expose] public noncomputable section

namespace UnifiedModel

/-- SGD with momentum `mu` and coupled weight decay `wd`. State: parameter, velocity. -/
def sgd (lr mu wd g : ℝ) (s : ℝ × ℝ) : ℝ × ℝ :=
  let buf := mu * s.2 + (g + wd * s.1)
  (s.1 - lr * buf, buf)

/-- The moving averages shared by Adam and AdamW, and the step they give. -/
def adamStep (t : ℕ) (lr beta1 beta2 eps m v : ℝ) : ℝ :=
  lr * (m / (1 - beta1 ^ t)) / (√v / √(1 - beta2 ^ t) + eps)

/-- Adam with coupled weight decay. State: parameter, first moment, second moment. -/
def adam (t : ℕ) (lr beta1 beta2 eps wd g : ℝ) (s : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  let g' := g + wd * s.1
  let m := beta1 * s.2.1 + (1 - beta1) * g'
  let v := beta2 * s.2.2 + (1 - beta2) * g' ^ 2
  (s.1 - adamStep t lr beta1 beta2 eps m v, m, v)

/-- AdamW: the decay acts on the parameter and not on the gradient. -/
def adamw (t : ℕ) (lr beta1 beta2 eps wd g : ℝ) (s : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  let m := beta1 * s.2.1 + (1 - beta1) * g
  let v := beta2 * s.2.2 + (1 - beta2) * g ^ 2
  ((1 - lr * wd) * s.1 - adamStep t lr beta1 beta2 eps m v, m, v)

end UnifiedModel
