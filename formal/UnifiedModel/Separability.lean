module

public import Mathlib.Analysis.Calculus.FDeriv.Add
public import Mathlib.Analysis.Calculus.FDeriv.Pi
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Tactic

/-!
# Separability of the gradient, and what it gives for training

Lemma `lem:apx:sep`, Corollary `cor:apx:onebackward` and Lemma `lem:apx:pointwise` of the
thesis. The hypothesis that each loss depends on its own block only is in the *type* of
`L`: `L i` takes the parameters of member `i` and nothing else. That the implementation
has that shape is not proved here; `tests/test_unified_training.py` checks it.
-/

@[expose] public section

namespace UnifiedModel

open Finset

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The loss that is backpropagated: the masked sum of the members' losses. -/
def fused {E : Type*} (m : ι → ℝ) (L : ι → E → ℝ) (P : ι → E) : ℝ := ∑ i, m i * L i (P i)

omit [DecidableEq ι] in
theorem fused_update [DecidableEq ι] {E : Type*} (m : ι → ℝ) (L : ι → E → ℝ) (P : ι → E)
    (i : ι) (x : E) :
    fused m L (Function.update P i x) = m i * L i x + ∑ k ∈ univ.erase i, m k * L k (P k) := by
  unfold fused
  rw [← add_sum_erase _ _ (mem_univ i), Function.update_self]
  congr 1
  refine sum_congr rfl fun k hk => ?_
  rw [Function.update_of_ne (ne_of_mem_erase hk)]

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- **Separability.** The derivative of the fused loss in block `i` is the mask times the
derivative of member `i`'s own loss. Only member `i`'s loss has to be differentiable. -/
theorem separability (m : ι → ℝ) (L : ι → E → ℝ) (P : ι → E) (i : ι)
    (h : DifferentiableAt ℝ (L i) (P i)) :
    HasFDerivAt (fun x => fused m L (Function.update P i x)) (m i • fderiv ℝ (L i) (P i))
      (P i) := by
  simp only [fused_update]
  exact (h.hasFDerivAt.const_mul (m i)).add_const _

/-- **One backward is `K` backwards.** The single derivative of the fused loss with respect
to the whole stack, read on block `i`, is the one member `i` gets on its own. -/
theorem one_backward (m : ι → ℝ) (L : ι → E → ℝ) (P : ι → E)
    (h : ∀ i, DifferentiableAt ℝ (L i) (P i)) (i : ι) (x : E) :
    fderiv ℝ (fused m L) P (Pi.single i x) = m i * fderiv ℝ (L i) (P i) x := by
  have key : HasFDerivAt (fused m L)
      (∑ k, m k • (fderiv ℝ (L k) (P k)).comp (ContinuousLinearMap.proj k)) P := by
    unfold fused
    refine HasFDerivAt.fun_sum fun k _ => ?_
    exact ((h k).hasFDerivAt.comp P (hasFDerivAt_apply k P)).const_mul (m k)
  rw [key.fderiv]
  simp [Pi.single_apply, apply_ite]

/-! ## Training -/

variable {κ S : Type*} [DecidableEq κ]

/-- The partial derivative of `f` with respect to coordinate `j`. -/
noncomputable def partialDeriv (f : (κ → ℝ) → ℝ) (θ : κ → ℝ) (j : κ) : ℝ :=
  deriv (fun x => f (Function.update θ j x)) (θ j)

theorem partialDeriv_fused (m : ι → ℝ) (L : ι → (κ → ℝ) → ℝ) (P : ι → κ → ℝ) (i : ι) (j : κ) :
    partialDeriv (fun θ => fused m L (Function.update P i θ)) (P i) j =
      m i * partialDeriv (L i) (P i) j := by
  unfold partialDeriv
  simp only [fused_update, deriv_add_const, deriv_const_mul_field]

/-- Training the stack: at step `n` one gradient of the fused loss, and then the rule at
every coordinate. `S` holds a coordinate's parameter, read by `val`, and its buffers. The
losses change with `n` because the minibatch does, and the mask `m` because members finish. -/
noncomputable def trainStacked (val : S → ℝ) (rule : ι → ℕ → ℝ → S → S)
    (m : ℕ → ι → ℝ) (L : ℕ → ι → (κ → ℝ) → ℝ) (s : ι → κ → S) : ℕ → ι → κ → S
  | 0 => s
  | n + 1 => fun i j =>
    let now := trainStacked val rule m L s n
    let P := fun i j => val (now i j)
    rule i n (partialDeriv (fun θ => fused (m n) (L n) (Function.update P i θ)) (P i) j)
      (now i j)

/-- A model on its own: `rule` at every coordinate, with gradient `G n` at step `n`. -/
def run (val : S → ℝ) (rule : ℕ → ℝ → S → S) (G : ℕ → (κ → ℝ) → κ → ℝ) (s : κ → S) :
    ℕ → κ → S
  | 0 => s
  | n + 1 => fun j =>
    rule n (G n (fun j => val (run val rule G s n j)) j) (run val rule G s n j)

/-- Training one model on its own, with its own loss. -/
noncomputable def trainAlone (val : S → ℝ) (rule : ℕ → ℝ → S → S)
    (L : ℕ → (κ → ℝ) → ℝ) (s : κ → S) : ℕ → κ → S :=
  run val rule (fun n => partialDeriv (L n)) s

/-- **Pointwise update.** For any rule that works coordinate by coordinate, and after any
number of steps, member `i` of the stack is where it would be had it trained alone. Its
own mask has to be 1; what the others' masks do does not matter. -/
theorem trainStacked_eq_trainAlone (val : S → ℝ) (rule : ι → ℕ → ℝ → S → S)
    (m : ℕ → ι → ℝ) (L : ℕ → ι → (κ → ℝ) → ℝ) (s : ι → κ → S) (i : ι)
    (hm : ∀ n, m n i = 1) (n : ℕ) :
    trainStacked val rule m L s n i = trainAlone val (rule i) (fun n => L n i) (s i) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    funext j
    have sep := partialDeriv_fused (m n) (L n)
      (fun i j => val (trainStacked val rule m L s n i j)) i j
    simp only [trainStacked, trainAlone, run] at ih ⊢
    rw [sep, hm, one_mul, ih]

omit [DecidableEq κ] in
/-- A rule that never moves the parameter leaves it still under any gradients. -/
theorem run_still (val : S → ℝ) (rule : ℕ → ℝ → S → S) (G : ℕ → (κ → ℝ) → κ → ℝ) (s : κ → S)
    (h : ∀ n g x, val (rule n g x) = val x) (n : ℕ) (j : κ) :
    val (run val rule G s n j) = val (s j) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [run, h, ih]

omit [DecidableEq κ] in
/-- Two rules that agree up to a relabelling `φ` of the buffers give the same parameters
when one is fed `c` times the gradient of the other. -/
theorem run_conj (val : S → ℝ) (rule rule' : ℕ → ℝ → S → S) (G : ℕ → (κ → ℝ) → κ → ℝ)
    (s : κ → S) (c : ℝ) (φ : S → S) (hval : ∀ x, val (φ x) = val x)
    (h : ∀ n g x, rule' n (c * g) (φ x) = φ (rule n g x)) (n : ℕ) :
    run val rule' (fun n θ j => c * G n θ j) (fun j => φ (s j)) n =
      fun j => φ (run val rule G s n j) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    funext j
    simp only [run, ih, hval, h]

end UnifiedModel
