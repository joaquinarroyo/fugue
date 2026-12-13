module

public import Mathlib.Analysis.SpecificLimits.Basic
public import Mathlib.Tactic
public import UnifiedModel.Rules
public import UnifiedModel.Separability

/-!
# What it takes to freeze a finished member

Proposition `prop:apx:freeze` of the thesis: what each optimizer does once the gradient is
zero, and that a zero learning rate does freeze.
-/

@[expose] public noncomputable section

namespace UnifiedModel

open Filter Topology

/-! ## SGD -/

/-- With neither momentum nor decay, a zero gradient does freeze. -/
theorem sgd_plain_still (lr : ℝ) (s : ℝ × ℝ) : (sgd lr 0 0 0 s).1 = s.1 := by simp [sgd]

/-- Coupled decay keeps shrinking the parameter without any gradient. -/
theorem sgd_decay_coast (lr wd : ℝ) (s : ℝ × ℝ) (k : ℕ) :
    ((sgd lr 0 wd 0)^[k] s).1 = (1 - lr * wd) ^ k * s.1 := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', sgd]
    simp only [ih]
    ring

/-- The velocity decays as `mu ^ k`. -/
theorem sgd_velocity (lr mu : ℝ) (s : ℝ × ℝ) (k : ℕ) :
    ((sgd lr mu 0 0)^[k] s).2 = mu ^ k * s.2 := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', sgd]
    simp only [ih]
    ring

/-- How far the parameter has moved `k` steps after its gradient became zero. -/
theorem sgd_momentum_coast (lr mu : ℝ) (hmu : mu ≠ 1) (s : ℝ × ℝ) (k : ℕ) :
    ((sgd lr mu 0 0)^[k] s).1 = s.1 - lr * s.2 * (mu * (1 - mu ^ k) / (1 - mu)) := by
  have h : 1 - mu ≠ 0 := fun h => hmu (by linarith)
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', sgd]
    simp only [ih, sgd_velocity]
    field_simp
    ring

/-- The accumulated displacement tends to `-lr * b * mu / (1 - mu)`. -/
theorem sgd_momentum_limit (lr mu : ℝ) (hmu : |mu| < 1) (s : ℝ × ℝ) :
    Tendsto (fun k => ((sgd lr mu 0 0)^[k] s).1 - s.1) atTop
      (𝓝 (-(lr * s.2 * (mu / (1 - mu))))) := by
  have h₁ : mu ≠ 1 := fun h => by simp [h] at hmu
  simp only [sgd_momentum_coast lr mu h₁]
  have h := tendsto_pow_atTop_nhds_zero_of_abs_lt_one hmu
  have : Tendsto (fun k : ℕ => s.1 - lr * s.2 * (mu * (1 - mu ^ k) / (1 - mu)) - s.1) atTop
      (𝓝 (s.1 - lr * s.2 * (mu * (1 - 0) / (1 - mu)) - s.1)) :=
    (((((h.const_sub 1).const_mul mu).div_const _).const_mul _).const_sub _).sub_const _
  convert this using 2
  ring

/-- At `mu = 0.9` that is nine steps the size of the last one. -/
example : (0.9 : ℝ) / (1 - 0.9) = 9 := by norm_num

/-- A velocity that a constant gradient `g` no longer changes is ten times `g`. -/
example (b g : ℝ) (h : b = 0.9 * b + g) : b = 10 * g := by linarith

/-! ## Adam -/

/-- With a zero gradient the moments decay as `a ^ k` and `b ^ k`. The step count goes on
from `t`. -/
theorem adam_moments (t : ℕ) (lr a b e : ℝ) (p m v : ℝ) (G : ℕ → (Unit → ℝ) → Unit → ℝ)
    (hG : ∀ n θ j, G n θ j = 0) (k : ℕ) :
    (run Prod.fst (fun n => adam (t + n + 1) lr a b e 0) G (fun _ => (p, m, v)) k ()).2 =
      (a ^ k * m, b ^ k * v) := by
  induction k with
  | zero => simp [run]
  | succ k ih =>
    simp only [run, adam, hG, ih, Prod.mk.injEq]
    constructor <;> ring

/-- Leaving out `e` and the bias correction, the `k`-th step is `(a / √b) ^ k` times the
first. -/
theorem adam_step_decay (lr a b m v : ℝ) (hb : 0 ≤ b) (k : ℕ) :
    lr * (a ^ k * m) / √(b ^ k * v) = (a / √b) ^ k * (lr * m / √v) := by
  have : √(b ^ k) = √b ^ k := by
    rw [Real.sqrt_eq_iff_eq_sq (by positivity) (by positivity), ← pow_mul, mul_comm, pow_mul,
      Real.sq_sqrt hb]
  rw [Real.sqrt_mul (by positivity), this, div_pow]
  ring

/-- With `e` and the bias correction in place, no step is zero. -/
theorem adam_step_ne_zero (t : ℕ) (lr a b e m v : ℝ) (hlr : lr ≠ 0) (ha₀ : 0 < a) (ha : a < 1)
    (he : 0 < e) (hm : m ≠ 0) (k : ℕ) :
    adamStep (t + k + 1) lr a b e (a ^ k * m) (b ^ k * v) ≠ 0 := by
  have h₁ : 1 - a ^ (t + k + 1) ≠ 0 := by
    have := pow_lt_one₀ ha₀.le ha (Nat.succ_ne_zero (t + k))
    exact (sub_pos.mpr this).ne'
  have h₂ : √(b ^ k * v) / √(1 - b ^ (t + k + 1)) + e ≠ 0 := by positivity
  exact div_ne_zero (mul_ne_zero hlr (div_ne_zero (mul_ne_zero (by positivity) hm) h₁)) h₂

/-- The ratio at the default values. -/
theorem adam_default_ratio : |(0.9 : ℝ) / √0.999 - 0.9005| < 0.0001 := by
  have h₁ : (0.99949 : ℝ) < √0.999 := Real.lt_sqrt_of_sq_lt (by norm_num)
  have h₂ : √(0.999 : ℝ) < 0.9995 := by
    rw [Real.sqrt_lt' (by norm_num)]
    norm_num
  have h₀ : (0 : ℝ) < √0.999 := by linarith
  rw [abs_lt]
  constructor
  · rw [lt_sub_iff_add_lt, lt_div_iff₀ h₀]
    nlinarith
  · rw [sub_lt_iff_lt_add, div_lt_iff₀ h₀]
    nlinarith

/-! ## AdamW -/

/-- With zero gradient and moments, the decoupled decay alone contracts the parameter. -/
theorem adamw_decay_coast (t : ℕ) (lr a b e wd p : ℝ) (G : ℕ → (Unit → ℝ) → Unit → ℝ)
    (hG : ∀ n θ j, G n θ j = 0) (k : ℕ) :
    run Prod.fst (fun n => adamw (t + n + 1) lr a b e wd) G (fun _ => (p, 0, 0)) k () =
      ((1 - lr * wd) ^ k * p, 0, 0) := by
  induction k with
  | zero => simp [run]
  | succ k ih =>
    simp only [run, adamw, hG, ih, adamStep, Prod.mk.injEq]
    refine ⟨?_, by ring, by ring⟩
    ring_nf

/-! ## A zero learning rate freezes

Any number of steps, any gradients, any buffers and any of the other hyperparameters. -/

theorem sgd_lr_zero (mu wd g : ℝ) (s : ℝ × ℝ) : (sgd 0 mu wd g s).1 = s.1 := by simp [sgd]

theorem adam_lr_zero (t : ℕ) (a c e wd g : ℝ) (s : ℝ × ℝ × ℝ) :
    (adam t 0 a c e wd g s).1 = s.1 := by simp [adam, adamStep]

theorem adamw_lr_zero (t : ℕ) (a c e wd g : ℝ) (s : ℝ × ℝ × ℝ) :
    (adamw t 0 a c e wd g s).1 = s.1 := by simp [adamw, adamStep]

variable {κ : Type*}

theorem sgd_frozen (mu wd : ℝ) (G : ℕ → (κ → ℝ) → κ → ℝ) (s : κ → ℝ × ℝ) (n : ℕ) (j : κ) :
    (run Prod.fst (fun _ => sgd 0 mu wd) G s n j).1 = (s j).1 :=
  run_still _ _ _ _ (fun _ g x => sgd_lr_zero mu wd g x) n j

theorem adam_frozen (t : ℕ) (a b e wd : ℝ) (G : ℕ → (κ → ℝ) → κ → ℝ) (s : κ → ℝ × ℝ × ℝ)
    (n : ℕ) (j : κ) :
    (run Prod.fst (fun n => adam (t + n + 1) 0 a b e wd) G s n j).1 = (s j).1 :=
  run_still _ _ _ _ (fun n g x => adam_lr_zero (t + n + 1) a b e wd g x) n j

theorem adamw_frozen (t : ℕ) (a b e wd : ℝ) (G : ℕ → (κ → ℝ) → κ → ℝ) (s : κ → ℝ × ℝ × ℝ)
    (n : ℕ) (j : κ) :
    (run Prod.fst (fun n => adamw (t + n + 1) 0 a b e wd) G s n j).1 = (s j).1 :=
  run_still _ _ _ _ (fun n g x => adamw_lr_zero (t + n + 1) a b e wd g x) n j

end UnifiedModel
