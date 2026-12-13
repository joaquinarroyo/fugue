module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Logic.Equiv.Fin.Basic
public import Mathlib.Tactic

/-!
# Pairing predictions with labels, and the samples an epoch drops

Propositions `prop:apx:idx` and `prop:apx:drop` of the thesis. `K` members, minibatches of
`B` samples.
-/

@[expose] public section

namespace UnifiedModel

variable {K B : ℕ} {α : Type*}

/-- A stacked tensor flattened in row-major order: position `r` holds row `r / B`,
column `r % B`. -/
def flatten (Y : Fin K → Fin B → α) (r : Fin (K * B)) : α := Y r.divNat r.modNat

/-- Position `i * B + j`. -/
def position (i : Fin K) (j : Fin B) : Fin (K * B) :=
  ⟨i * B + j, by
    calc i * B + j < i * B + B := by omega
      _ = (i + 1) * B := by ring
      _ ≤ K * B := Nat.mul_le_mul_right B i.isLt⟩

theorem position_eq (i : Fin K) (j : Fin B) : position i j = finProdFinEquiv (i, j) := by
  ext
  simp [position, finProdFinEquiv, mul_comm, add_comm]

/-- Row `i * B + j` of the flattened tensor is entry `(i, j)`. -/
theorem flatten_position (Y : Fin K → Fin B → α) (i : Fin K) (j : Fin B) :
    flatten Y (position i j) = Y i j := by
  have h := finProdFinEquiv.symm_apply_apply (i, j)
  rw [← position_eq] at h
  exact congrArg (fun x : Fin K × Fin B => Y x.1 x.2) h

/-- Every position comes from exactly one member and sample. -/
theorem position_bijective : Function.Bijective fun x : Fin K × Fin B => position x.1 x.2 := by
  simpa only [position_eq] using (finProdFinEquiv (m := K) (n := B)).bijective

/-- `y.repeat(K)`: the labels of one minibatch, `K` times over. -/
def tile (K : ℕ) (y : Fin B → α) (r : Fin (K * B)) : α := y r.modNat

/-- When the members share the labels, repeating them is flattening the stack of copies. -/
theorem tile_position (y : Fin B → α) (i : Fin K) (j : Fin B) : tile K y (position i j) = y j :=
  flatten_position (fun _ => y) i j

/-- The fused loss: adding over the flattened batch and dividing by `B` is adding each
member's mean. -/
theorem fused_loss (loss : α → α → ℝ) (Y' Y : Fin K → Fin B → α) :
    (∑ r, loss (flatten Y' r) (flatten Y r)) / B =
      ∑ i, (∑ j, loss (Y' i j) (Y i j)) / B := by
  rw [← Finset.sum_div, ← Fintype.sum_prod_type',
    ← position_bijective.sum_comp fun r => loss (flatten Y' r) (flatten Y r)]
  simp only [flatten_position]

/-- Samples left out of an epoch of `N` when the last, incomplete minibatch is dropped. -/
theorem dropped (N B : ℕ) : N - N / B * B = N % B := by
  have := Nat.div_add_mod' N B
  omega

theorem dropped_fraction (N B : ℕ) (hB : 0 < B) :
    ((N % B : ℕ) : ℝ) / N ≤ ((B - 1 : ℕ) : ℝ) / N := by
  have : N % B ≤ B - 1 := Nat.le_sub_one_of_lt (Nat.mod_lt N hB)
  gcongr

end UnifiedModel
