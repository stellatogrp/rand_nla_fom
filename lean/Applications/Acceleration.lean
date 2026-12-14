import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

/-! The estimating-sequence bound used for the accelerated proximal solve.
q = √(μ/Lφ). Coordinates are translated by the exact proximal minimizer. -/
namespace Applications.Proximal
open scoped InnerProductSpace

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Rewriting Nesterov's recurrence with the auxiliary estimating-sequence point z. -/
theorem acceleration_coordinates {q μ : ℝ} (hq : 0 < q) (hμ : 0 < μ) (x₀ x g : H) :
    let z := x + ((1-q)/q) • (x-x₀)
    let y := x + ((1-q)/(1+q)) • (x-x₀)
    let x' := y - (q^2/μ) • g
    x-y = q • (y-z) ∧
    x' + ((1-q)/q) • (x'-x) = (1-q) • z + q • y - (q/μ) • g := by
  dsimp only
  constructor <;> match_scalars <;> field_simp <;> ring

/-- One potential contraction from the smooth descent bound and two
strong-convexity inequalities at the extrapolated point y. -/
theorem accelerated_step {q μ : ℝ} (hμ : 0 < μ) (hq : 0 < q) (hq' : q ≤ 1)
    (y z g : H) {f f' fy : ℝ}
    (hdesc : f' ≤ fy - q^2/(2*μ)*‖g‖^2)
    (hx : fy + ⟪g,q • (y-z)⟫_ℝ ≤ f)
    (hstar : fy - ⟪g,y⟫_ℝ + μ/2*‖y‖^2 ≤ 0) :
    f' + μ/2*‖(1-q) • z + q • y - (q/μ) • g‖^2 ≤ (1-q)*(f + μ/2*‖z‖^2) := by
  have hq₁ : 0 ≤ 1-q := by linarith
  have hconv : ‖(1-q) • z+q • y‖^2 ≤ (1-q)*‖z‖^2 + q*‖y‖^2 := by
    rw [norm_add_sq_real, norm_smul, norm_smul, real_inner_smul_left, real_inner_smul_right]
    simp only [Real.norm_eq_abs, abs_of_nonneg hq₁, abs_of_pos hq]
    have h := mul_nonneg (mul_nonneg hq.le hq₁) (sq_nonneg ‖z-y‖)
    rw [norm_sub_sq_real] at h
    nlinarith
  rw [real_inner_smul_right, inner_sub_right] at hx
  rw [norm_sub_sq_real, real_inner_smul_right, inner_add_left, real_inner_smul_left,
    real_inner_smul_left, real_inner_comm g z, real_inner_comm g y, norm_smul, Real.norm_eq_abs,
    abs_of_pos (div_pos hq hμ)]
  have cross : μ*(q/μ) = q := by field_simp
  have sq : μ/2*(q/μ)^2 = q^2/(2*μ) := by field_simp
  nlinarith only [hdesc, mul_le_mul_of_nonneg_left hx hq₁,
    mul_nonpos_of_nonneg_of_nonpos hq.le hstar, mul_le_mul_of_nonneg_left hconv (show 0 ≤ μ/2 by positivity),
    congrArg (fun a => a * ((1-q)*⟪g,z⟫_ℝ + q*⟪g,y⟫_ℝ)) cross,
    congrArg (fun a => a * ‖g‖^2) sq]

omit [InnerProductSpace ℝ H] in
/-- Iterating the potential bound with reset momentum (z₀ = x₀). -/
theorem accelerated_objective {α μ : ℝ} (hα : 0 ≤ α) (hμ : 0 ≤ μ)
    (f : ℕ → ℝ) (z : ℕ → H)
    (h : ∀ n, f (n+1) + μ/2*‖z (n+1)‖^2 ≤ α*(f n + μ/2*‖z n‖^2)) (n : ℕ) :
    f n ≤ α^n*(f 0 + μ/2*‖z 0‖^2) := by
  have hE (k : ℕ) : f k + μ/2*‖z k‖^2 ≤ α^k * (f 0 + μ/2*‖z 0‖^2) := by
    induction k with
    | zero => simp
    | succ k ih => simpa only [pow_succ', mul_assoc] using (h k).trans (mul_le_mul_of_nonneg_left ih hα)
  exact (le_add_of_nonneg_right (by positivity)).trans (hE n)

end Applications.Proximal
