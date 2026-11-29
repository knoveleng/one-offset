import Mathlib

/-!
# Additive split of a linearised effect (result 5) and the averaged offset (result 6)

Modelling. For result 5 the response is affine in the perturbation, `z δ = z₀ + L δ` with `L` an `ℝ`-linear map
between arbitrary real modules. For result 6 the releases are `i : Fin n`, `0 < n`, with matrices `A i` and inputs
`x i`; `Ā = (1/n) ∑ A i`, `x̃ = (1/n) ∑ x i`.
-/

set_option linter.style.longLine false

open Finset Matrix

namespace Decision

/-- Result 5: for an affine response, the full effect of `δ_off + δ_dep` is the sum of the two separate effects. -/
theorem split_additive {V W : Type*} [AddCommGroup V] [Module ℝ V] [AddCommGroup W] [Module ℝ W]
    (L : V →ₗ[ℝ] W) (z₀ : W) (z : V → W) (hz : ∀ δ, z δ = z₀ + L δ) (δ_off δ_dep δ_full : V)
    (hδ : δ_full = δ_off + δ_dep) :
    z δ_full - z₀ = (z δ_off - z₀) + (z δ_dep - z₀) := by
  simp only [hz, hδ, map_add]
  abel

/-- Result 6: the release-averaged update decomposes into the update of the averages plus the averaged
covariance term. -/
theorem averaged_offset {m d n : ℕ} (hn : 0 < n) (A : Fin n → Matrix (Fin m) (Fin d) ℝ)
    (x : Fin n → Fin d → ℝ) :
    (1 / (n : ℝ)) • ∑ i, A i *ᵥ x i =
      ((1 / (n : ℝ)) • ∑ i, A i) *ᵥ ((1 / (n : ℝ)) • ∑ i, x i) +
        (1 / (n : ℝ)) • ∑ i, (A i - (1 / (n : ℝ)) • ∑ j, A j) *ᵥ (x i - (1 / (n : ℝ)) • ∑ j, x j) := by
  set Ab := (1 / (n : ℝ)) • ∑ i, A i
  set xt := (1 / (n : ℝ)) • ∑ i, x i
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hA : ∑ i, A i = (n : ℝ) • Ab := by
    simp only [Ab, smul_smul, mul_one_div_cancel hn', one_smul]
  have hx : ∑ i, x i = (n : ℝ) • xt := by
    simp only [xt, smul_smul, mul_one_div_cancel hn', one_smul]
  clear_value Ab xt
  have hS : ∑ i, (A i - Ab) *ᵥ (x i - xt) = ∑ i, A i *ᵥ x i - (n : ℝ) • (Ab *ᵥ xt) := by
    simp only [sub_mulVec, mulVec_sub, sum_sub_distrib]
    rw [← sum_mulVec, ← mulVec_sum, hA, hx, smul_mulVec, mulVec_smul, sum_const, card_univ,
      Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ]
    abel
  rw [hS, smul_sub, smul_smul, one_div_mul_cancel hn', one_smul]
  abel

end Decision
