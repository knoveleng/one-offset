import Mathlib

/-!
# Order averaging for binary items (result 9) and single-class accuracy (result 10)

Modelling. For `K = 2` the positions are the natural numbers `1, 2` and reversal sends `p ↦ 3 − p`; `a p` is the
score of the answer shown at position `p`. For result 10 the items are `Fin N`, `0 < N`, with labels in any type
with decidable equality, and accuracy is `(1/N) · #{i | ŷ i = y i}`.
-/

set_option linter.style.longLine false

open Finset

namespace Decision

/-- Result 9: the order-averaged score does not depend on the presentation position `p ∈ {1, 2}`, and is `1/2`
when the two position scores are `π` and `1 − π`. -/
theorem order_average_binary (a : ℕ → ℝ) (p : ℕ) (hp : p = 1 ∨ p = 2) :
    (a p + a (3 - p)) / 2 = (a 1 + a 2) / 2 ∧
      ∀ π : ℝ, a 1 = π → a 2 = 1 - π → (a p + a (3 - p)) / 2 = 1 / 2 := by
  have h : (a p + a (3 - p)) / 2 = (a 1 + a 2) / 2 := by
    rcases hp with rfl | rfl
    · rfl
    · norm_num; ring
  refine ⟨h, fun π h1 h2 => ?_⟩
  rw [h, h1, h2]; ring

/-- The same statement with positions `Fin 2` and reversal `Fin.rev`. -/
theorem order_average_binary_fin (a : Fin 2 → ℝ) (p : Fin 2) :
    (a p + a p.rev) / 2 = (a 0 + a 1) / 2 ∧
      ∀ π : ℝ, a 0 = π → a 1 = 1 - π → (a p + a p.rev) / 2 = 1 / 2 := by
  have h : (a p + a p.rev) / 2 = (a 0 + a 1) / 2 := by
    fin_cases p
    · rfl
    · simp [Fin.rev]; ring
  refine ⟨h, fun π h1 h2 => ?_⟩
  rw [h, h1, h2]; ring

/-- Accuracy `(1/N) · #{i | ŷ i = y i}`. -/
noncomputable def accuracy {α : Type*} [DecidableEq α] {N : ℕ} (yhat y : Fin N → α) : ℝ :=
  (1 / (N : ℝ)) * ((univ.filter fun i => yhat i = y i).card : ℝ)

/-- Result 10: on a single-class benchmark accuracy is the rate of predicting that class, and the constant
predictor of that class has accuracy `1`. -/
theorem single_class_rate {α : Type*} [DecidableEq α] {N : ℕ} (hN : 0 < N) (y yhat : Fin N → α) (ystar : α)
    (hy : ∀ i, y i = ystar) :
    accuracy yhat y = (1 / (N : ℝ)) * ((univ.filter fun i => yhat i = ystar).card : ℝ) ∧
      accuracy (fun _ => ystar) y = 1 := by
  refine ⟨by simp [accuracy, hy], ?_⟩
  have hN' : (N : ℝ) ≠ 0 := by exact_mod_cast hN.ne'
  simp [accuracy, hy, hN']

end Decision
