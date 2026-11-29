import Mathlib

/-!
# The calibrated offset (results 1--4)

Modelling. Hidden states are vectors `Fin n → ℝ`, a weight update is `ΔW : Matrix (Fin m) (Fin n) ℝ` acting by
`Matrix.mulVec` (`*ᵥ`). The `N` calibration tokens are `xs : Fin N → Fin n → ℝ` with `0 < N`, and their mean is
`x̄ = N⁻¹ • ∑ t, xs t`. Squared norms are sums of squared coordinates.
-/

set_option linter.style.longLine false

open Finset Matrix

namespace Decision

/-- The calibration mean `x̄ = N⁻¹ ∑ₜ xₜ`. -/
noncomputable def mean {n N : ℕ} (xs : Fin N → Fin n → ℝ) : Fin n → ℝ := (N : ℝ)⁻¹ • ∑ t, xs t

lemma sum_sub_mean {n N : ℕ} (hN : 0 < N) (xs : Fin N → Fin n → ℝ) : ∑ t, (xs t - mean xs) = 0 := by
  have hN' : (N : ℝ) ≠ 0 := by exact_mod_cast hN.ne'
  rw [sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, mean, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul,
    mul_inv_cancel₀ hN', one_smul, sub_self]

/-- Result 1: the decomposition `ΔW x = ΔW x̄ + ΔW (x − x̄)` is exact, and the centred part sums to zero over the
calibration tokens. -/
theorem offset_exact {m n N : ℕ} (hN : 0 < N) (ΔW : Matrix (Fin m) (Fin n) ℝ) (xs : Fin N → Fin n → ℝ)
    (x : Fin n → ℝ) :
    ΔW *ᵥ x = ΔW *ᵥ mean xs + ΔW *ᵥ (x - mean xs) ∧ ∑ t, ΔW *ᵥ (xs t - mean xs) = 0 := by
  refine ⟨by rw [mulVec_sub]; abel, ?_⟩
  have h := congrArg (mulVecLin ΔW) (sum_sub_mean hN xs)
  rw [map_sum, map_zero] at h
  simpa using h

/-- Result 2: `b = ΔW x̄` is the best constant approximation of `yₜ = ΔW xₜ` in summed squared error. -/
theorem offset_best_constant {m n N : ℕ} (hN : 0 < N) (ΔW : Matrix (Fin m) (Fin n) ℝ)
    (xs : Fin N → Fin n → ℝ) (c : Fin m → ℝ) :
    ∑ t, ∑ i, ((ΔW *ᵥ xs t) i - (ΔW *ᵥ mean xs) i) ^ 2 ≤ ∑ t, ∑ i, ((ΔW *ᵥ xs t) i - c i) ^ 2 := by
  set y : Fin N → Fin m → ℝ := fun t => ΔW *ᵥ xs t
  set b := ΔW *ᵥ mean xs
  -- coordinatewise, the residuals `yₜ − b` sum to zero
  have hsum : ∀ i, ∑ t, (y t i - b i) = 0 := by
    intro i
    have h := congrFun (offset_exact hN ΔW xs 0).2 i
    simpa [Finset.sum_apply, mulVec_sub] using h
  rw [sum_comm, sum_comm (f := fun t i => (y t i - c i) ^ 2)]
  refine sum_le_sum fun i _ => ?_
  have key : ∀ t, (y t i - c i) ^ 2 = (y t i - b i) ^ 2 + 2 * (b i - c i) * (y t i - b i) + (b i - c i) ^ 2 :=
    fun t => by ring
  simp only [key, sum_add_distrib, ← mul_sum, hsum, mul_zero, add_zero, sum_const, card_univ, Fintype.card_fin]
  have : 0 ≤ N • (b i - c i) ^ 2 := nsmul_nonneg (sq_nonneg _) _
  linarith

/-- Result 3: for a factored update `ΔW = B A` the offset `ΔW x̄ = B (A x̄)` lies in the column space of `B`;
for a rank-one update `ΔW = u vᵀ` (outer product `vecMulVec u v`) one has `ΔW x = (v ⬝ x) u`. -/
theorem offset_lowrank {m n r : ℕ} (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (ΔW : Matrix (Fin m) (Fin n) ℝ) (hΔ : ΔW = B * A) (xbar : Fin n → ℝ) :
    ΔW *ᵥ xbar = B *ᵥ (A *ᵥ xbar) ∧ ΔW *ᵥ xbar ∈ LinearMap.range (mulVecLin B) := by
  subst hΔ
  rw [mulVec_mulVec]
  exact ⟨rfl, ⟨A *ᵥ xbar, by simp [mulVec_mulVec]⟩⟩

/-- Result 3, rank-one case. -/
theorem offset_lowrank_rank_one {m n : ℕ} (u : Fin m → ℝ) (v x : Fin n → ℝ) :
    vecMulVec u v *ᵥ x = (v ⬝ᵥ x) • u := by
  ext i
  simp [mulVec, vecMulVec, dotProduct, mul_sum, mul_comm, mul_left_comm]

/-- Result 3, rank-one case written as `col u * row v`. -/
theorem offset_lowrank_col_row {m n : ℕ} (u : Fin m → ℝ) (v x : Fin n → ℝ) :
    (replicateCol (Fin 1) u * replicateRow (Fin 1) v) *ᵥ x = (v ⬝ᵥ x) • u := by
  rw [← offset_lowrank_rank_one]
  congr 1
  ext i j
  simp [vecMulVec, mul_apply]

/-- The offset model's added term at position `pos` of a prompt of length `len`: `b_last` at the final position,
`b_rest` elsewhere. The prompt argument is present but unused, as in the model. -/
def addTerm {P : Type*} {m : ℕ} (b_last b_rest : Fin m → ℝ) (_prompt : P) (pos len : ℕ) : Fin m → ℝ :=
  if pos + 1 = len then b_last else b_rest

/-- Result 4: the added vector depends on the position only, not on which prompt (item) it is added to. -/
theorem offset_no_item_info {P : Type*} {m : ℕ} (b_last b_rest : Fin m → ℝ) (p₁ p₂ : P) (pos len : ℕ) :
    addTerm b_last b_rest p₁ pos len = addTerm b_last b_rest p₂ pos len := rfl

end Decision
