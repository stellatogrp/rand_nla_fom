import Paper.ApplicationPrimitives
import Mathlib

/-! ADMM in the two regimes of `prop:admm`. Here a and b in the lift
are subgradients divided by c, T is E*, and r = √ρ.
Component attainment and the reduced resolvents for closed proper convex
objectives are proved in `ADMMProx`. -/

namespace Applications.ADMM

variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [NormedAddCommGroup Y] [NormedSpace ℝ Y]
variable (T : Y →L[ℝ] X) (E : X → Y) (A : X → Set X) (B : Y → Set Y)

theorem lift_iff (r : ℝ) (x : X) (z v d : Y) (s : X) :
    Lift T E A B r x z v d s ↔ ∃ a ∈ A x, ∃ b ∈ B z,
      d = E x - z ∧ v = z - b ∧ r • s = a + T b - T d := by
  constructor
  · rintro ⟨a, ha, b, hb, h₁, h₂, rfl⟩
    have hv : v = z-b := by linear_combination (norm := abel) -h₂
    rw [hv] at h₁
    simp only [map_sub] at h₁
    exact ⟨a, ha, b, hb, rfl, hv, by simp only [map_sub]; linear_combination (norm := abel) h₁⟩
  · rintro ⟨a, ha, b, hb, rfl, rfl, hs⟩
    exact ⟨a, ha, b, hb, by rw [hs]; simp only [map_sub]; abel, by abel, rfl⟩

theorem zeros (r : ℝ) (x : X) (z : Y) :
    (∃ v, Lift T E A B r x z v 0 0) ↔
      E x = z ∧ ∃ a ∈ A x, ∃ b ∈ B z, a + T b = 0 := by
  constructor
  · rintro ⟨v, hv⟩
    obtain ⟨a, ha, b, hb, hd, _, hs⟩ := (lift_iff ..).mp hv
    exact ⟨sub_eq_zero.mp hd.symm, a, ha, b, hb, by simpa using hs.symm⟩
  · rintro ⟨hx, a, ha, b, hb, hs⟩
    exact ⟨_, (lift_iff ..).mpr ⟨a, ha, b, hb, by simp [hx], rfl, by simp [hs]⟩⟩

/-- The zero-ρ lift is exactly the corrected second solve with Tℓ = a (scaled units). -/
theorem unregularized (x : X) (z v d : Y) :
    Lift T E A B 0 x z v d 0 ↔ ∃ ℓ, T ℓ ∈ A x ∧
      d - ℓ ∈ B z ∧ d = E x - z ∧ v = z - (d - ℓ) := by
  rw [lift_iff]
  constructor
  · rintro ⟨a, ha, b, hb, hd, hv, hs⟩
    have he : T (d-b) = a := by rw [map_sub]; simp at hs; abel_nf at hs ⊢; grind
    have hb' : d - (d - b) = b := by abel
    exact ⟨d-b, he ▸ ha, by simpa only [hb'] using hb, hd, by simpa only [hb'] using hv⟩
  · rintro ⟨ℓ, ha, hb, hd, hv⟩
    exact ⟨_, ha, _, hb, hd, hv, by rw [map_sub]; simp⟩

/-- The block triangular system for the exact first and second subproblems. -/
theorem exact_solve {ρ : ℝ} (w : Y) (t x a : X) (z b : Y)
    (h₁ : a + T (E x - w) + ρ • (x - t) = 0)
    (h₂ : z + b = 2 • E x - w) :
    let v := w - 2 • E x + 2 • z
    T w + ρ • t = T (E x) + ρ • x + a ∧
      -w = -(2 • E x) + z + b ∧ w = 2 • E x - 2 • z + v := by
  rw [map_sub, smul_sub] at h₁
  exact ⟨by linear_combination (norm := abel) -h₁,
    by linear_combination (norm := abel) -h₂, by abel⟩

/-- The two proximal optimality inclusions give an exact lifted resolvent,
also when r = 0, when only the first coordinate of the reduced state is used. -/
theorem resolvent_range (r : ℝ) (w : Y) (t : X)
    (h₁ : ∃ x, ∃ a ∈ A x, a + T (E x-w) + r^2 • (x-t) = 0)
    (h₂ : ∀ v, ∃ z, v-z ∈ B z) :
    ∃ x z v d s, Lift T E A B r x z v d s ∧
      w = d + (E x-z+v) ∧ r • t = s + r • x := by
  obtain ⟨x,a,ha,hx⟩ := h₁
  obtain ⟨z,hz⟩ := h₂ (2 • E x-w)
  let b := 2 • E x-w-z
  let d := E x-z
  refine ⟨x,z,z-b,d,r • (t-x),(lift_iff ..).mpr ⟨a,ha,b,hz,rfl,rfl,?_⟩,
    by dsimp [b,d]; abel, by module⟩
  simp only [b,d,map_sub,map_nsmul,smul_sub,smul_smul,← sq] at *
  linear_combination (norm := abel) -hx

theorem residuals (r : ℝ) (x a t : X) (z b w : Y) :
    let d := E x - z
    let q := a + T b - T d
    let rf := a + T (E x - w) + r^2 • (x-t)
    let rg := z + b - 2 • E x + w
    rf + T rg = q + r^2 • (x-t) ∧ E x - b - w = -d - rg := by
  dsimp only
  simp only [map_add, map_sub, map_nsmul]
  exact ⟨by abel, by abel⟩

/-- Coordinates of the two stopping-test vectors, including the auxiliary update. -/
theorem regularized_tests {r : ℝ} (hr : r ≠ 0) (x a t : X) (z b w : Y) :
    let d := E x - z
    let q := a + T b - T d
    let s := r⁻¹ • q
    let rf := a + T (E x - w) + r^2 • (x-t)
    let rg := z + b - 2 • E x + w
    d + (E x - b) - w = -rg ∧
    s + r • x - r • t = r⁻¹ • (rf + T rg) ∧
    t - (r^2)⁻¹ • q = x - (r^2)⁻¹ • (rf + T rg) := by
  dsimp only
  obtain ⟨h,_⟩ := residuals T E r x a t z b w
  rw [h]
  refine ⟨by abel, ?_, ?_⟩ <;> match_scalars
  all_goals field_simp
  all_goals ring

/-- The exact second solve in the zero-ρ algorithm gives q = 0 and r_g = −e. -/
theorem unregularized_tests (x : X) (z ℓ w : Y) :
    let d := E x - z
    let b := d - ℓ
    let e := E x + ℓ - w
    T ℓ + T b - T d = 0 ∧ z + b - 2 • E x + w = -e ∧
    E x - b - w = z + ℓ - w ∧ d + (E x - b) - w = e := by
  dsimp only; simp only [map_sub]
  exact ⟨by abel, by abel, by abel, by abel⟩

omit [NormedAddCommGroup X] [NormedSpace ℝ X] in
theorem multiplier_update (c : ℝ) (hc : c ≠ 0) (p z z' w d : Y)
    (hw : w = z - c⁻¹ • p) (hd : d = E x - z') :
    c • (z' - (w - d)) = p + c • (E x - z) := by
  rw [hw, hd]
  simp only [smul_sub, smul_smul, mul_inv_cancel₀ hc, one_smul]
  abel

/-- A single KKT estimate for both ρ > 0 and ρ = 0, with q expressed as r • s. -/
theorem terminal (c r δ : ℝ) (hc : 0 ≤ c) (hr : 0 ≤ r) (hδ : 0 ≤ δ)
    (a s : X) (b d : Y) (hstat : a + T b = c • (T d + r • s))
    (hstop : ‖d‖^2 + ‖s‖^2 ≤ δ^2) :
    ‖d‖ ≤ δ ∧ ‖a + T b‖ ≤ c * δ * (‖T‖ + r) := by
  have hd : ‖d‖ ≤ δ := by nlinarith [sq_nonneg ‖s‖, norm_nonneg d]
  have hs : ‖s‖ ≤ δ := by nlinarith [sq_nonneg ‖d‖, norm_nonneg s]
  refine ⟨hd, ?_⟩
  rw [hstat, norm_smul, Real.norm_eq_abs, abs_of_nonneg hc]
  calc
    _ ≤ c * (‖T d‖ + ‖r • s‖) := mul_le_mul_of_nonneg_left (norm_add_le ..) hc
    _ ≤ c * (‖T‖ * δ + r * δ) := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hr]
      gcongr
      exact (T.le_opNorm d).trans (by gcongr)
    _ = _ := by ring

section Monotonicity

variable {D Z : Type*} [NormedAddCommGroup D] [InnerProductSpace ℝ D]
  [NormedAddCommGroup Z] [InnerProductSpace ℝ Z]

open scoped InnerProductSpace

/-- The lifted ADMM block operator is monotone. All arguments are differences
of two graph points, so the subdifferential terms are nonnegative. -/
theorem block_monotone (E : D →ₗ[ℝ] Z) (T : Z →ₗ[ℝ] D)
    (hadj : ∀ x z, ⟪x,T z⟫_ℝ = ⟪E x,z⟫_ℝ) (x a : D) (z v b : Z)
    (ha : 0 ≤ ⟪x,a⟫_ℝ) (hb : 0 ≤ ⟪z,b⟫_ℝ) :
    0 ≤ ⟪x,a + T z - T v⟫_ℝ + ⟪z,-E x + b + v⟫_ℝ + ⟪v,E x-z⟫_ℝ := by
  simp only [inner_sub_right, inner_add_right, inner_neg_right, hadj]
  rw [real_inner_comm z (E x), real_inner_comm v (E x), real_inner_comm v z]
  linarith

end Monotonicity
end Applications.ADMM
