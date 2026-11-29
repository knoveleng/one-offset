# Lean 4 formalization (Lean v4.35.0, Mathlib v4.35.0)

Build: `lake build` (`.lake/packages` is a symlink to the prebuilt Mathlib of `../../readout/formal`).
Axiom check: `lake env lean Formal/Axioms.lean` (all theorems: `propext`, `Classical.choice`, `Quot.sound`).
All theorems are in namespace `Decision`. Vectors are `Fin n → ℝ`, matrices `Matrix (Fin m) (Fin n) ℝ` with `*ᵥ`.

1. `offset_exact` — exactness of `ΔW x = ΔW x̄ + ΔW (x − x̄)` and zero-sum centred part — `Formal/Offset.lean` — mean `x̄ = N⁻¹ • ∑ xs t` (def `mean`), `0 < N`.
2. `offset_best_constant` — `b = ΔW x̄` is the best constant in summed squared error — `Formal/Offset.lean` — squared norm as `∑ i, (·)^2`; proof via `∑(y−c)² = ∑(y−b)² + N(b−c)²`.
3. `offset_lowrank` (+ `offset_lowrank_rank_one`, `offset_lowrank_col_row`) — offset of a factored update lies in col(B); rank-1 `u vᵀ x = (v·x) u` — `Formal/Offset.lean` — column space as `LinearMap.range (mulVecLin B)`; rank-1 as `vecMulVec u v` and as `replicateCol (Fin 1) u * replicateRow (Fin 1) v`.
4. `offset_no_item_info` — the offset added term depends on position only — `Formal/Offset.lean` — `addTerm b_last b_rest prompt pos len := if pos + 1 = len then b_last else b_rest`; proof `rfl`.
5. `split_additive` — effect of `δ_off + δ_dep` is the sum of the separate effects for `z δ = z₀ + L δ` — `Formal/Split.lean` — `L` any `ℝ`-linear map between real modules.
6. `averaged_offset` — release-averaged update = update of averages + averaged covariance term — `Formal/Split.lean` — releases `Fin n`, `0 < n`, averages written `(1/n) • ∑`.
7. `shared_base_bias` (+ `shared_base_bias_independent`) — shared base error adds `E[e₀²]`-type bias; uncorrelated errors give an unbiased product — `Formal/Bias.lean` — finite `Ω`, weights with `∑ p = 1`, `E f = ∑ p ω * f ω`; nonnegativity of `p` not needed, omitted.
8. `split_half_attenuation` (+ `split_half_attenuation_self`) — split-half correlation = `ρ √(λᵢ λⱼ)`; self case `= λᵢ` — `Formal/Bias.lean` — pure real algebra, `vᵢ, vⱼ, λᵢ, λⱼ > 0`; `c > 0` not needed, omitted.
9. `order_average_binary` (+ `order_average_binary_fin`) — K = 2 order-averaged score is position-free and is 1/2 for scores `π, 1 − π` — `Formal/Order.lean` — positions `ℕ` with `p ∈ {1,2}`, reversal `3 − p`; also `Fin 2` with `Fin.rev`.
10. `single_class_rate` — on a single-class set accuracy = rate of predicting that class; constant predictor has accuracy 1 — `Formal/Order.lean` — `accuracy ŷ y = (1/N) * #{i | ŷ i = y i}`, labels in any `DecidableEq` type, `0 < N` (used only for the second part).
