import Mathlib

/-!
# Shared-base bias (result 7) and split-half attenuation (result 8)

Modelling. A finite probability space is a `Fintype Ω` with weights `p ω ≥ 0`, `∑ p = 1`; the expectation is
`E f = ∑ ω, p ω * f ω`. Estimates are `g + e − e₀` with constant signal `g` and random error terms. Result 8 is
pure real algebra.
-/

set_option linter.style.longLine false

open Finset

namespace Decision

variable {Ω : Type*} [Fintype Ω]

/-- Expectation on a finite probability space. -/
def E (p : Ω → ℝ) (f : Ω → ℝ) : ℝ := ∑ ω, p ω * f ω

lemma E_add (p f g : Ω → ℝ) : E p (fun ω => f ω + g ω) = E p f + E p g := by
  simp [E, mul_add, sum_add_distrib]

lemma E_sub (p f g : Ω → ℝ) : E p (fun ω => f ω - g ω) = E p f - E p g := by
  simp [E, mul_sub, sum_sub_distrib]

lemma E_const_mul (p f : Ω → ℝ) (c : ℝ) : E p (fun ω => c * f ω) = c * E p f := by
  simp [E, mul_sum, mul_left_comm]

lemma E_const (p : Ω → ℝ) (hp : ∑ ω, p ω = 1) (c : ℝ) : E p (fun _ => c) = c := by
  simp [E, ← sum_mul, hp]

/-- Result 7: the product of two estimates sharing the base error `e₀` has expectation
`gᵢ gⱼ + E[eᵢ eⱼ] − E[eᵢ e₀] − E[eⱼ e₀] + E[e₀²]`; the shared `E[e₀²]` term is the bias. -/
theorem shared_base_bias (p : Ω → ℝ) (hp : ∑ ω, p ω = 1) (ei ej e0 : Ω → ℝ)
    (hi : E p ei = 0) (hj : E p ej = 0) (h0 : E p e0 = 0) (gi gj : ℝ) :
    E p (fun ω => (gi + ei ω - e0 ω) * (gj + ej ω - e0 ω)) =
      gi * gj + E p (fun ω => ei ω * ej ω) - E p (fun ω => ei ω * e0 ω) - E p (fun ω => ej ω * e0 ω) +
        E p (fun ω => e0 ω ^ 2) := by
  have h : (fun ω => (gi + ei ω - e0 ω) * (gj + ej ω - e0 ω)) = fun ω =>
      (gi * gj + gi * ej ω - gi * e0 ω + gj * ei ω - gj * e0 ω + ei ω * ej ω - ei ω * e0 ω - ej ω * e0 ω)
        + e0 ω ^ 2 := by
    funext ω; ring
  rw [h]
  simp only [E_add, E_sub, E_const_mul, E_const p hp, hi, hj, h0]
  ring

/-- Result 7, second part: if the two error terms are uncorrelated (independent bases) and all errors have mean
zero, the product is unbiased for `gᵢ gⱼ`. -/
theorem shared_base_bias_independent (p : Ω → ℝ) (hp : ∑ ω, p ω = 1)
    (ei e0 ej' e0' : Ω → ℝ) (hi : E p ei = 0) (h0 : E p e0 = 0) (hj : E p ej' = 0) (h0' : E p e0' = 0)
    (hunc : E p (fun ω => (ei ω - e0 ω) * (ej' ω - e0' ω)) = 0) (gi gj : ℝ) :
    E p (fun ω => (gi + ei ω - e0 ω) * (gj + ej' ω - e0' ω)) = gi * gj := by
  have h : (fun ω => (gi + ei ω - e0 ω) * (gj + ej' ω - e0' ω)) = fun ω =>
      gi * gj + gi * (ej' ω - e0' ω) + gj * (ei ω - e0 ω) + (ei ω - e0 ω) * (ej' ω - e0' ω) := by
    funext ω; ring
  rw [h]
  simp only [E_add, E_sub, E_const_mul, E_const p hp, hunc, hi, h0, hj, h0']
  ring

/-- Result 8 (the paper's `c > 0` is not needed and is dropped): halving the data scales each reliability by `λ`, and the observed correlation is the true
correlation `ρ = c / √(vᵢ vⱼ)` attenuated by `√(λᵢ λⱼ)`. -/
theorem split_half_attenuation (c vi vj li lj : ℝ) (hvi : 0 < vi) (hvj : 0 < vj)
    (hli : 0 < li) (hlj : 0 < lj) :
    c / Real.sqrt ((vi / li) * (vj / lj)) = c / Real.sqrt (vi * vj) * Real.sqrt (li * lj) := by
  rw [div_mul_div_comm, Real.sqrt_div (mul_pos hvi hvj).le]
  have h1 : 0 < Real.sqrt (vi * vj) := Real.sqrt_pos.2 (mul_pos hvi hvj)
  have h2 : 0 < Real.sqrt (li * lj) := Real.sqrt_pos.2 (mul_pos hli hlj)
  field_simp

/-- Result 8, the case `i = j`: the self-correlation of a halved score equals its reliability `λᵢ`. -/
theorem split_half_attenuation_self (vi li : ℝ) (hvi : 0 < vi) (hli : 0 < li) :
    vi / Real.sqrt ((vi / li) * (vi / li)) = li := by
  rw [Real.sqrt_mul_self (div_pos hvi hli).le]
  field_simp

end Decision
