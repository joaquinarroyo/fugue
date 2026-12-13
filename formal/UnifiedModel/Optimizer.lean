module

public import Mathlib.Tactic
public import UnifiedModel.Generated
public import UnifiedModel.Rules

/-!
# The recorded steps are the rules of an isolated model

The definitions in `Generated` come from a training run of fugue and from the source of
the CUDA kernels it calls. Each theorem says
that what was recorded for a member is the rule of `Rules.lean` applied to that member's
own parameter, gradient, buffers and hyperparameters: nothing of the other one enters.
-/

@[expose] public section

namespace UnifiedModel

open Generated

/-! ## Members with hyperparameters of their own -/

theorem sgdMembers_eq (lr₀ mu₀ wd₀ lr₁ mu₁ wd₁ p₀ g₀ b₀ p₁ g₁ b₁ : ℝ) :
    sgdMembers lr₀ mu₀ wd₀ lr₁ mu₁ wd₁ p₀ g₀ b₀ p₁ g₁ b₁ =
      (sgd lr₀ mu₀ wd₀ g₀ (p₀, b₀), sgd lr₁ mu₁ wd₁ g₁ (p₁, b₁)) := by
  simp only [sgdMembers, sgd, Prod.mk.injEq]
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> ring

theorem adamMembers_eq (t : ℕ)
    (lr₀ a₀ c₀ e₀ wd₀ lr₁ a₁ c₁ e₁ wd₁ p₀ g₀ m₀ v₀ p₁ g₁ m₁ v₁ : ℝ) :
    adamMembers t lr₀ a₀ c₀ e₀ wd₀ lr₁ a₁ c₁ e₁ wd₁ p₀ g₀ m₀ v₀ p₁ g₁ m₁ v₁ =
      (adam t lr₀ a₀ c₀ e₀ wd₀ g₀ (p₀, m₀, v₀), adam t lr₁ a₁ c₁ e₁ wd₁ g₁ (p₁, m₁, v₁)) := by
  simp only [adamMembers, adam, adamStep, Prod.mk.injEq]
  refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_, ?_⟩ <;> ring_nf

theorem adamwMembers_eq (t : ℕ)
    (lr₀ a₀ c₀ e₀ wd₀ lr₁ a₁ c₁ e₁ wd₁ p₀ g₀ m₀ v₀ p₁ g₁ m₁ v₁ : ℝ) :
    adamwMembers t lr₀ a₀ c₀ e₀ wd₀ lr₁ a₁ c₁ e₁ wd₁ p₀ g₀ m₀ v₀ p₁ g₁ m₁ v₁ =
      (adamw t lr₀ a₀ c₀ e₀ wd₀ g₀ (p₀, m₀, v₀),
        adamw t lr₁ a₁ c₁ e₁ wd₁ g₁ (p₁, m₁, v₁)) := by
  simp only [adamwMembers, adamw, adamStep, Prod.mk.injEq]
  refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_, ?_⟩ <;> ring_nf

/-! ## Members that agree on every hyperparameter

One optimizer over the stacked tensor. The recorded formula is elementwise, so it holds
at each coordinate of each member. -/

theorem sgdShared_eq (lr mu wd p g b : ℝ) : sgdShared lr mu wd p g b = sgd lr mu wd g (p, b) := by
  simp only [sgdShared, sgd, Prod.mk.injEq]
  constructor <;> ring

theorem adamShared_eq (t : ℕ) (lr a c e wd p g m v : ℝ) :
    adamShared t lr a c e wd p g m v = adam t lr a c e wd g (p, m, v) := by
  simp only [adamShared, adam, adamStep, Prod.mk.injEq]
  refine ⟨?_, ?_, ?_⟩ <;> ring_nf

theorem adamwShared_eq (t : ℕ) (lr a c e wd p g m v : ℝ) :
    adamwShared t lr a c e wd p g m v = adamw t lr a c e wd g (p, m, v) := by
  simp only [adamwShared, adamw, adamStep, Prod.mk.injEq]
  refine ⟨?_, ?_, ?_⟩ <;> ring_nf

/-! ## The terms the kernel skips when a hyperparameter is zero -/

theorem sgdNoDecay_eq (lr₀ mu₀ lr₁ mu₁ p₀ g₀ b₀ p₁ g₁ b₁ : ℝ) :
    sgdNoDecay lr₀ mu₀ lr₁ mu₁ p₀ g₀ b₀ p₁ g₁ b₁ =
      (sgd lr₀ mu₀ 0 g₀ (p₀, b₀), sgd lr₁ mu₁ 0 g₁ (p₁, b₁)) := by
  simp only [sgdNoDecay, sgd, Prod.mk.injEq]
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> ring

/-- Without momentum there is no buffer, and the parameter moves as if it were ignored. -/
theorem sgdNoMomentum_eq (lr₀ wd₀ lr₁ wd₁ p₀ g₀ p₁ g₁ b₀ b₁ : ℝ) :
    sgdNoMomentum lr₀ wd₀ lr₁ wd₁ p₀ g₀ p₁ g₁ =
      ((sgd lr₀ 0 wd₀ g₀ (p₀, b₀)).1, (sgd lr₁ 0 wd₁ g₁ (p₁, b₁)).1) := by
  simp only [sgdNoMomentum, sgd, Prod.mk.injEq]
  constructor <;> ring

theorem sgdPlain_eq (lr₀ lr₁ p₀ g₀ p₁ g₁ b₀ b₁ : ℝ) :
    sgdPlain lr₀ lr₁ p₀ g₀ p₁ g₁ =
      ((sgd lr₀ 0 0 g₀ (p₀, b₀)).1, (sgd lr₁ 0 0 g₁ (p₁, b₁)).1) := by
  simp only [sgdPlain, sgd, Prod.mk.injEq]
  constructor <;> ring

theorem adamNoDecay_eq (t : ℕ) (lr₀ a₀ c₀ e₀ lr₁ a₁ c₁ e₁ p₀ g₀ m₀ v₀ p₁ g₁ m₁ v₁ : ℝ) :
    adamNoDecay t lr₀ a₀ c₀ e₀ lr₁ a₁ c₁ e₁ p₀ g₀ m₀ v₀ p₁ g₁ m₁ v₁ =
      (adam t lr₀ a₀ c₀ e₀ 0 g₀ (p₀, m₀, v₀), adam t lr₁ a₁ c₁ e₁ 0 g₁ (p₁, m₁, v₁)) := by
  simp only [adamNoDecay, adam, adamStep, Prod.mk.injEq]
  refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_, ?_⟩ <;> ring_nf

theorem adamwNoDecay_eq (t : ℕ) (lr₀ a₀ c₀ e₀ lr₁ a₁ c₁ e₁ p₀ g₀ m₀ v₀ p₁ g₁ m₁ v₁ : ℝ) :
    adamwNoDecay t lr₀ a₀ c₀ e₀ lr₁ a₁ c₁ e₁ p₀ g₀ m₀ v₀ p₁ g₁ m₁ v₁ =
      (adamw t lr₀ a₀ c₀ e₀ 0 g₀ (p₀, m₀, v₀), adamw t lr₁ a₁ c₁ e₁ 0 g₁ (p₁, m₁, v₁)) := by
  simp only [adamwNoDecay, adamw, adamStep, Prod.mk.injEq]
  refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_, ?_⟩ <;> ring_nf

/-! ## Mixed precision

AMP multiplies the loss, and with it every gradient, by a factor the members share; the
kernel divides it back. Whatever the factor, the step is the one without it. -/

theorem sgdScaled_eq (lr₀ mu₀ wd₀ lr₁ mu₁ wd₁ S p₀ g₀ b₀ p₁ g₁ b₁ : ℝ) (hS : S ≠ 0) :
    sgdScaled lr₀ mu₀ wd₀ lr₁ mu₁ wd₁ S p₀ (S * g₀) b₀ p₁ (S * g₁) b₁ =
      (sgd lr₀ mu₀ wd₀ g₀ (p₀, b₀), sgd lr₁ mu₁ wd₁ g₁ (p₁, b₁)) := by
  simp only [sgdScaled, sgd, mul_div_cancel_left₀ _ hS, Prod.mk.injEq]
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> ring

theorem adamScaled_eq (t : ℕ)
    (lr₀ a₀ c₀ e₀ wd₀ lr₁ a₁ c₁ e₁ wd₁ S p₀ g₀ m₀ v₀ p₁ g₁ m₁ v₁ : ℝ) (hS : S ≠ 0) :
    adamScaled t lr₀ a₀ c₀ e₀ wd₀ lr₁ a₁ c₁ e₁ wd₁ S p₀ (S * g₀) m₀ v₀ p₁ (S * g₁) m₁ v₁ =
      (adam t lr₀ a₀ c₀ e₀ wd₀ g₀ (p₀, m₀, v₀), adam t lr₁ a₁ c₁ e₁ wd₁ g₁ (p₁, m₁, v₁)) := by
  simp only [adamScaled, adam, adamStep, mul_div_cancel_left₀ _ hS, Prod.mk.injEq]
  refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_, ?_⟩ <;> ring_nf

theorem adamwScaled_eq (t : ℕ)
    (lr₀ a₀ c₀ e₀ wd₀ lr₁ a₁ c₁ e₁ wd₁ S p₀ g₀ m₀ v₀ p₁ g₁ m₁ v₁ : ℝ) (hS : S ≠ 0) :
    adamwScaled t lr₀ a₀ c₀ e₀ wd₀ lr₁ a₁ c₁ e₁ wd₁ S p₀ (S * g₀) m₀ v₀ p₁ (S * g₁) m₁ v₁ =
      (adamw t lr₀ a₀ c₀ e₀ wd₀ g₀ (p₀, m₀, v₀),
        adamw t lr₁ a₁ c₁ e₁ wd₁ g₁ (p₁, m₁, v₁)) := by
  simp only [adamwScaled, adamw, adamStep, mul_div_cancel_left₀ _ hS, Prod.mk.injEq]
  refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_, ?_⟩ <;> ring_nf

/-! ## A member that finished

Once member 0 has used up its epochs the recorded step is the one of a bucket where it has
a zero learning rate, and its parameter stays where it was, whatever its gradient and
buffers. -/

theorem sgdFrozen_eq (lr₀ mu₀ wd₀ lr₁ mu₁ wd₁ p₀ g₀ b₀ p₁ g₁ b₁ : ℝ) :
    sgdFrozen lr₀ mu₀ wd₀ lr₁ mu₁ wd₁ p₀ g₀ b₀ p₁ g₁ b₁ =
      (sgd 0 mu₀ wd₀ g₀ (p₀, b₀), sgd lr₁ mu₁ wd₁ g₁ (p₁, b₁)) := by
  simp only [sgdFrozen, sgd, Prod.mk.injEq]
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> ring

theorem adamFrozen_eq (t : ℕ)
    (lr₀ a₀ c₀ e₀ wd₀ lr₁ a₁ c₁ e₁ wd₁ p₀ g₀ m₀ v₀ p₁ g₁ m₁ v₁ : ℝ) :
    adamFrozen t lr₀ a₀ c₀ e₀ wd₀ lr₁ a₁ c₁ e₁ wd₁ p₀ g₀ m₀ v₀ p₁ g₁ m₁ v₁ =
      (adam t 0 a₀ c₀ e₀ wd₀ g₀ (p₀, m₀, v₀), adam t lr₁ a₁ c₁ e₁ wd₁ g₁ (p₁, m₁, v₁)) := by
  simp only [adamFrozen, adam, adamStep, Prod.mk.injEq]
  refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_, ?_⟩ <;> ring_nf

theorem adamwFrozen_eq (t : ℕ)
    (lr₀ a₀ c₀ e₀ wd₀ lr₁ a₁ c₁ e₁ wd₁ p₀ g₀ m₀ v₀ p₁ g₁ m₁ v₁ : ℝ) :
    adamwFrozen t lr₀ a₀ c₀ e₀ wd₀ lr₁ a₁ c₁ e₁ wd₁ p₀ g₀ m₀ v₀ p₁ g₁ m₁ v₁ =
      (adamw t 0 a₀ c₀ e₀ wd₀ g₀ (p₀, m₀, v₀),
        adamw t lr₁ a₁ c₁ e₁ wd₁ g₁ (p₁, m₁, v₁)) := by
  simp only [adamwFrozen, adamw, adamStep, Prod.mk.injEq]
  refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_, ?_⟩ <;> ring_nf

theorem sgd_lr_zero (mu wd g : ℝ) (s : ℝ × ℝ) : (sgd 0 mu wd g s).1 = s.1 := by simp [sgd]

theorem adam_lr_zero (t : ℕ) (a c e wd g : ℝ) (s : ℝ × ℝ × ℝ) :
    (adam t 0 a c e wd g s).1 = s.1 := by simp [adam, adamStep]

theorem adamw_lr_zero (t : ℕ) (a c e wd g : ℝ) (s : ℝ × ℝ × ℝ) :
    (adamw t 0 a c e wd g s).1 = s.1 := by simp [adamw, adamStep]

end UnifiedModel
