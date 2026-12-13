module

public import UnifiedModel.Rules
public import UnifiedModel.Separability

/-!
# Adding the losses against averaging them

Proposition `prop:apx:sumavg` of the thesis. Averaging multiplies every gradient by
`c = 1 / K`; the statements hold for any `c` with the stated conditions.
-/

@[expose] public noncomputable section

namespace UnifiedModel

variable {κ : Type*}

/-! ## SGD -/

theorem sgd_scale (c lr mu g : ℝ) (s : ℝ × ℝ) :
    sgd lr mu 0 (c * g) (s.1, c * s.2) =
      ((sgd (c * lr) mu 0 g s).1, c * (sgd (c * lr) mu 0 g s).2) := by
  simp only [sgd, Prod.mk.injEq]
  constructor <;> ring

/-- Without weight decay, the mean at rate `lr` is the sum at rate `c * lr`, with or
without momentum and at every step. -/
theorem sgd_mean_is_lower_rate (c lr mu : ℝ) (G : ℕ → (κ → ℝ) → κ → ℝ) (p : κ → ℝ) (n : ℕ)
    (j : κ) :
    (run Prod.fst (fun _ => sgd lr mu 0) (fun n θ j => c * G n θ j) (fun j => (p j, 0)) n j).1 =
      (run Prod.fst (fun _ => sgd (c * lr) mu 0) G (fun j => (p j, 0)) n j).1 := by
  have h := run_conj Prod.fst (fun _ => sgd (c * lr) mu 0) (fun _ => sgd lr mu 0) G
    (fun j => (p j, 0)) c (fun s => (s.1, c * s.2)) (fun _ => rfl)
    (fun _ g x => sgd_scale c lr mu g x) n
  simp only [mul_zero] at h
  rw [h]

/-- With coupled decay no rate makes up for the mean: whatever `lr'`, some parameter and
gradient tell the two apart in one step. -/
theorem sgd_decay_no_rate (c lr mu wd : ℝ) (hc : c ≠ 1) (hlr : lr ≠ 0) (hwd : wd ≠ 0)
    (lr' : ℝ) :
    ∃ p g, (sgd lr mu wd (c * g) (p, 0)).1 ≠ (sgd lr' mu wd g (p, 0)).1 := by
  by_contra h
  push Not at h
  have h₁ := h 1 0
  have h₂ := h 0 1
  simp only [sgd] at h₁ h₂
  have e₁ : (lr - lr') * wd = 0 := by linarith
  have e : lr = lr' := by
    rcases mul_eq_zero.mp e₁ with h | h
    · linarith
    · exact absurd h hwd
  have e₂ : lr * (c - 1) = 0 := by rw [← e] at h₂; linarith
  rcases mul_eq_zero.mp e₂ with h | h
  · exact hlr h
  · exact hc (by linarith)

/-! ## Adam -/

theorem adamStep_scale (t : ℕ) (c lr a b e m v : ℝ) (hc : 0 < c) :
    adamStep t lr a b (c * e) (c * m) (c ^ 2 * v) = adamStep t lr a b e m v := by
  unfold adamStep
  rw [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le,
    show c * √v / √(1 - b ^ t) + c * e = c * (√v / √(1 - b ^ t) + e) by ring,
    show lr * (c * m / (1 - a ^ t)) = c * (lr * (m / (1 - a ^ t))) by ring,
    mul_div_mul_left _ _ hc.ne']

theorem adam_scale (t : ℕ) (c lr a b e g : ℝ) (hc : 0 < c) (s : ℝ × ℝ × ℝ) :
    adam t lr a b (c * e) 0 (c * g) (s.1, c * s.2.1, c ^ 2 * s.2.2) =
      ((adam t lr a b e 0 g s).1, c * (adam t lr a b e 0 g s).2.1,
        c ^ 2 * (adam t lr a b e 0 g s).2.2) := by
  have hm : a * (c * s.2.1) + (1 - a) * (c * g + 0 * s.1) =
      c * (a * s.2.1 + (1 - a) * (g + 0 * s.1)) := by ring
  have hv : b * (c ^ 2 * s.2.2) + (1 - b) * (c * g + 0 * s.1) ^ 2 =
      c ^ 2 * (b * s.2.2 + (1 - b) * (g + 0 * s.1) ^ 2) := by ring
  simp only [adam, hm, hv, adamStep_scale t c lr a b e _ _ hc]

/-- Without decay, scaling Adam's gradients by `c` is using `e / c` in place of `e`, at
every step. -/
theorem adam_mean_is_larger_eps (c lr a b e : ℝ) (hc : 0 < c) (G : ℕ → (κ → ℝ) → κ → ℝ)
    (p : κ → ℝ) (n : ℕ) (j : κ) :
    (run Prod.fst (fun n => adam (n + 1) lr a b e 0) (fun n θ j => c * G n θ j)
        (fun j => (p j, 0, 0)) n j).1 =
      (run Prod.fst (fun n => adam (n + 1) lr a b (e / c) 0) G (fun j => (p j, 0, 0)) n j).1 := by
  have h := run_conj Prod.fst (fun n => adam (n + 1) lr a b (e / c) 0)
    (fun n => adam (n + 1) lr a b e 0) G (fun j => (p j, 0, 0)) c
    (fun s => (s.1, c * s.2.1, c ^ 2 * s.2.2)) (fun _ => rfl)
    (fun n g x => by
      have := adam_scale (n + 1) c lr a b (e / c) g hc x
      rwa [mul_div_cancel₀ e hc.ne'] at this) n
  simp only [mul_zero] at h
  rw [h]

/-- Adam's first step, from zero moments. -/
theorem adam_first (lr a b e wd g p : ℝ) (ha : a < 1) (hb : b < 1) :
    (adam 1 lr a b e wd g (p, 0, 0)).1 =
      p - lr * (g + wd * p) / (|g + wd * p| + e) := by
  have ha' : 1 - a ≠ 0 := by linarith
  have hb' : √(1 - b) ≠ 0 := (Real.sqrt_pos.mpr (by linarith)).ne'
  simp only [adam, adamStep, mul_zero, zero_add, pow_one]
  rw [mul_div_cancel_left₀ _ ha', Real.sqrt_mul (by linarith), Real.sqrt_sq_eq_abs,
    mul_div_cancel_left₀ _ hb']

/-- The invariance needs `e = 0`: with `e > 0` the first step already differs. -/
theorem adam_not_invariant (c lr a b e : ℝ) (hc : 0 < c) (hc₁ : c ≠ 1) (hlr : lr ≠ 0)
    (ha : a < 1) (hb : b < 1) (he : 0 < e) :
    ∃ p g, (adam 1 lr a b e 0 (c * g) (p, 0, 0)).1 ≠ (adam 1 lr a b e 0 g (p, 0, 0)).1 := by
  refine ⟨0, 1, fun h => ?_⟩
  rw [adam_first _ _ _ _ _ _ _ ha hb, adam_first _ _ _ _ _ _ _ ha hb] at h
  simp only [mul_one, mul_zero, add_zero, abs_of_pos hc, abs_one, zero_sub, neg_inj] at h
  rw [div_eq_div_iff (by positivity) (by positivity)] at h
  have : lr * e * (c - 1) = 0 := by linarith
  rcases mul_eq_zero.mp this with h | h
  · exact (mul_ne_zero hlr he.ne') h
  · exact hc₁ (by linarith)

/-- With coupled decay, no rate makes up for the mean in Adam either. -/
theorem adam_decay_no_rate (c lr a b e wd : ℝ) (hc : 0 < c) (hc₁ : c ≠ 1) (hlr : lr ≠ 0)
    (ha : a < 1) (hb : b < 1) (he : 0 ≤ e) (hwd : wd ≠ 0) (lr' : ℝ) :
    ∃ p g, (adam 1 lr a b e wd (c * g) (p, 0, 0)).1 ≠ (adam 1 lr' a b e wd g (p, 0, 0)).1 := by
  by_cases h' : lr' = 0
  · refine ⟨0, 1, fun h => ?_⟩
    rw [adam_first _ _ _ _ _ _ _ ha hb, adam_first _ _ _ _ _ _ _ ha hb, h'] at h
    simp only [mul_one, mul_zero, add_zero, abs_of_pos hc, zero_sub, zero_div,
      neg_zero, neg_eq_zero] at h
    exact (div_ne_zero (mul_ne_zero hlr hc.ne') (by positivity)) h
  · refine ⟨-c / wd, 1, fun h => ?_⟩
    rw [adam_first _ _ _ _ _ _ _ ha hb, adam_first _ _ _ _ _ _ _ ha hb,
      mul_div_cancel₀ _ hwd] at h
    have hne : (1 : ℝ) + -c ≠ 0 := fun h => hc₁ (by linarith)
    have hpos : |(1 : ℝ) + -c| + e ≠ 0 := by
      have := abs_pos.mpr hne
      positivity
    have : lr' * (1 + -c) / (|1 + -c| + e) = 0 := by
      simp only [mul_one, add_neg_cancel, mul_zero, zero_div] at h
      linarith
    exact (div_ne_zero (mul_ne_zero h' hne) hpos) this

/-! ## AdamW -/

theorem adamw_scale (t : ℕ) (c lr a b e wd g : ℝ) (hc : 0 < c) (s : ℝ × ℝ × ℝ) :
    adamw t lr a b (c * e) wd (c * g) (s.1, c * s.2.1, c ^ 2 * s.2.2) =
      ((adamw t lr a b e wd g s).1, c * (adamw t lr a b e wd g s).2.1,
        c ^ 2 * (adamw t lr a b e wd g s).2.2) := by
  have hm : a * (c * s.2.1) + (1 - a) * (c * g) = c * (a * s.2.1 + (1 - a) * g) := by ring
  have hv : b * (c ^ 2 * s.2.2) + (1 - b) * (c * g) ^ 2 =
      c ^ 2 * (b * s.2.2 + (1 - b) * g ^ 2) := by ring
  simp only [adamw, hm, hv, adamStep_scale t c lr a b e _ _ hc]

/-- With `e = 0` and the same rate, AdamW gives the same parameters with the mean as with
the sum, decay included, at every step. -/
theorem adamw_mean_eq_sum (c lr a b wd : ℝ) (hc : 0 < c) (G : ℕ → (κ → ℝ) → κ → ℝ)
    (p : κ → ℝ) (n : ℕ) (j : κ) :
    (run Prod.fst (fun n => adamw (n + 1) lr a b 0 wd) (fun n θ j => c * G n θ j)
        (fun j => (p j, 0, 0)) n j).1 =
      (run Prod.fst (fun n => adamw (n + 1) lr a b 0 wd) G (fun j => (p j, 0, 0)) n j).1 := by
  have h := run_conj Prod.fst (fun n => adamw (n + 1) lr a b 0 wd)
    (fun n => adamw (n + 1) lr a b 0 wd) G (fun j => (p j, 0, 0)) c
    (fun s => (s.1, c * s.2.1, c ^ 2 * s.2.2)) (fun _ => rfl)
    (fun n g x => by
      have := adamw_scale (n + 1) c lr a b 0 wd g hc x
      rwa [mul_zero] at this) n
  simp only [mul_zero] at h
  rw [h]

/-- Raising the rate to `K * lr` to make up for the mean takes the decay to `K` times the
original: this is the whole step of a member with zero gradient and moments. -/
theorem adamw_compensated_decay (t : ℕ) (K lr a b e wd p : ℝ) :
    (adamw t (K * lr) a b e wd 0 (p, 0, 0)).1 = p - K * (lr * wd * p) := by
  simp only [adamw, adamStep]
  ring_nf

end UnifiedModel
