import Mathlib

/-! OSQP residuals, reordered DRS and the deterministic GMRES work constants.
The exact-arithmetic Krylov search and its Chebyshev bound are proved in
`Applications.GMRES`. -/

namespace Applications.OSQP
open scoped InnerProductSpace

variable {H X Y : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [NormedAddCommGroup X] [NormedSpace ℝ X] [NormedAddCommGroup Y] [NormedSpace ℝ Y]

/-- Reflection in the affine first resolvent intertwines the two relaxed DRS orders. -/
theorem reorder (M : H →ₗ[ℝ] H) (b w : H) (G : H → H) (θ : ℝ) :
    let F := fun x => M x + b
    let R := fun x => (2:ℝ) • F x - x
    R (w + θ • (G (R w) - F w)) =
      R w + θ • (F ((2:ℝ) • G (R w) - R w) - G (R w)) := by
  dsimp only
  simp only [map_add, map_smul, map_sub]
  module

theorem kkt_residual (τ : ℝ) (hτ : τ ≠ 0) (x h w : X) :
    x + τ⁻¹ • h - w = τ⁻¹ • (h + τ • (x-w)) := by
  simp only [smul_add, smul_smul, inv_mul_cancel₀ hτ, one_smul]; abel

theorem schur_residual (T : Y →L[ℝ] X) (ρ : ℝ) (hρ : ρ ≠ 0)
    (h : X) (a ν w : Y) :
    h + T ν + ρ • T (a - ρ⁻¹ • ν - w) = h + ρ • T (a-w) := by
  simp only [map_sub, map_smul, smul_sub, smul_smul, mul_inv_cancel₀ hρ, one_smul]
  abel

/-- Squared residual bound valid also at a GMRES restart. -/
theorem gmres_step (r Kr next : H) {Λ : ℝ} (hΛ : 1 < Λ)
    (hsym : ‖r‖^2 ≤ ⟪r, Kr⟫_ℝ) (hop : ‖Kr‖ ≤ Λ*‖r‖)
    (hmin : ∀ t : ℝ, ‖next‖ ≤ ‖r - t • Kr‖) :
    ‖next‖^2 ≤ (1 - 1/Λ^2)*‖r‖^2 := by
  have hp : 0 < Λ := by linarith
  have h := pow_le_pow_left₀ (norm_nonneg next) (hmin (1/Λ^2)) 2
  rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg (by positivity)] at h
  have hk := pow_le_pow_left₀ (norm_nonneg Kr) hop 2
  field_simp at h ⊢
  apply le_of_mul_le_mul_right (a := Λ^2) _ (sq_pos_of_pos hp)
  nlinarith [mul_nonneg (sq_nonneg Λ) (sub_nonneg.mpr hsym)]

theorem geometric {α : ℝ} (ha : 0 ≤ α) (e : ℕ → ℝ) (h : ∀ j, e (j+1) ≤ α*e j)
    (j : ℕ) : e j ≤ α^j * e 0 := by
  induction j with
  | zero => simp
  | succ j ih => simpa only [pow_succ', mul_assoc] using
      (h j).trans (mul_le_mul_of_nonneg_left ih ha)

/-- Relative geometric factors, with t = √κ. -/
theorem schur_factor {t Λ : ℝ} (ht : 1 ≤ t) (htΛ : t ≤ Λ) (hΛ : 1 < Λ) :
    ((t-1)/(t+1))^2 ≤ ((Λ-1)/(Λ+1))^2 ∧ ((Λ-1)/(Λ+1))^2 < 1-1/Λ^2 := by
  have ht' : 0 < t+1 := by linarith
  have hΛ' : 0 < Λ+1 := by linarith
  have hΛ₀ : 0 < Λ := by linarith
  constructor
  · apply pow_le_pow_left₀ (div_nonneg (by linarith) ht'.le)
    apply (div_le_div_iff₀ ht' hΛ').mpr
    linarith
  · rw [div_pow, lt_sub_iff_add_lt, ← lt_sub_iff_add_lt']
    field_simp
    nlinarith [mul_pos (sub_pos.mpr hΛ) (sq_pos_of_pos hΛ₀), sq_nonneg (Λ-1)]

/-- Initial graph checks retain the two-block residual before Schur elimination.
Here u = ‖rₓ‖/√τ, v = √ρ‖r_z‖, and a = √(ρ/τ)‖A‖. -/
theorem schur_warm_start (u v a : ℝ) :
    4*(u+a*v)^2 ≤ 4*(1+a^2)*(u^2+v^2) := by nlinarith [sq_nonneg (a*u-v)]

/-- The block quadratic form of the scaled KKT operator, with the off-diagonal
blocks cancelling by adjointness. -/
theorem scaled_coercive {D : Type*} [NormedAddCommGroup D] [InnerProductSpace ℝ D]
    (x : H) (z : D) (P : H → H) (A : H → D) (T : D → H) (k : ℝ)
    (hP : 0 ≤ ⟪x,P x⟫_ℝ) (hadj : ⟪x,T z⟫_ℝ = ⟪z,A x⟫_ℝ) :
    ‖x‖^2 + ‖z‖^2 ≤ ⟪x,x+P x+k • T z⟫_ℝ + ⟪z,z-k • A x⟫_ℝ := by
  simp only [inner_add_right, inner_sub_right, real_inner_smul_right,
    real_inner_self_eq_norm_sq, hadj]
  linarith

omit [NormedSpace ℝ Y] in
/-- Restrict the scaled KKT operator to (x,0). This bounds the upper Rayleigh
quotient of Q/τ by Λ². Here P and A already include their diagonal scalings. -/
theorem schur_rayleigh (x Px : H) (Ax : Y) {Λ : ℝ} (hP : 0 ≤ ⟪x,Px⟫_ℝ)
    (hop : ‖x+Px‖^2 + ‖Ax‖^2 ≤ Λ^2*‖x‖^2) :
    ‖x‖^2 ≤ ‖x‖^2 + ⟪x,Px⟫_ℝ + ‖Ax‖^2 ∧
    ‖x‖^2 + ⟪x,Px⟫_ℝ + ‖Ax‖^2 ≤ Λ^2*‖x‖^2 := by
  rw [norm_add_sq_real] at hop
  constructor <;> linarith [sq_nonneg ‖Ax‖, sq_nonneg ‖Px‖]

/-- Weighted graph coordinates for the tested inexact KKT solution. -/
theorem graph_coordinates (x h w : X) (Ax ν z wz : Y) (τ ρ : ℝ) :
    let X₁ := (x, Ax)
    let U := (τ⁻¹ • h, -(ρ⁻¹ • ν))
    let X₂ := (x-τ⁻¹ • h, z)
    let V := ((0:X), Ax+ρ⁻¹ • ν-z)
    X₁-X₂ = (τ⁻¹ • h, Ax-z) ∧ X₁-X₂ = U+V ∧
    X₁+U-(w,wz) = (x+τ⁻¹ • h-w, Ax-ρ⁻¹ • ν-wz) := by
  dsimp only; refine ⟨?_,?_,?_⟩ <;> ext <;> simp <;> abel

theorem terminal {τ ρ δ h p : ℝ} (hτ : 0 < τ) (hρ : 0 < ρ)
    (hδ : 0 ≤ δ)
    (hstop : h^2/τ + ρ*p^2 ≤ δ^2) :
    h ≤ Real.sqrt τ * δ ∧ p ≤ δ / Real.sqrt ρ := by
  have h1 : h^2 ≤ δ^2*τ := (div_le_iff₀ hτ).mp (by nlinarith [mul_nonneg hρ.le (sq_nonneg p)])
  have h2 : ρ*p^2 ≤ δ^2 := by linarith [div_nonneg (sq_nonneg h) hτ.le]
  constructor
  · exact le_of_pow_le_pow_left₀ (by norm_num : 2 ≠ 0) (by positivity)
      (by rw [mul_pow, Real.sq_sqrt hτ.le]; linarith)
  · apply (le_div_iff₀ (Real.sqrt_pos.mpr hρ)).mpr
    exact le_of_pow_le_pow_left₀ (by norm_num : 2 ≠ 0) hδ
      (by rw [mul_pow, Real.sq_sqrt hρ.le]; linarith)

end Applications.OSQP
