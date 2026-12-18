import PPM.CancellationDefs

/-! Exact checks of the relative test and the two inner steps in `ex:gd-cancellation`. -/
namespace PPM.Cancellation
noncomputable section

open Real

def step (x w : V) := w - (2/(γ+2)) • (w + γ • H w - x)
def y := step x₀ x₀
def center (j : ℕ) := x₀ - ((j:ℝ)*γ) • H y
def relative (x w : V) := ‖w + γ • H w - x‖ ≤ σ * ‖w-x‖

private theorem rt : (√2 : ℝ)^2 = 2 := Real.sq_sqrt (by norm_num)
private theorem cube : (√2 : ℝ)^3 = 2 * √2 := by rw [pow_succ, rt]
private theorem η : 2/(γ+2) = (10 - √2)/14 := by
  unfold γ
  field_simp
  nlinarith [rt]

private theorem y_eq : y = !₂[(4+√2)/8, 8*(3-√2)/7] := by
  rw [y, step, η, add_sub_cancel_left]
  ext i
  fin_cases i <;> norm_num [H, x₀, γ, m] <;> linarith only [rt, cube]

private theorem displacement : γ • H y = !₂[(10+√2)/32, 16/7] := by
  rw [y_eq]
  ext i
  fin_cases i <;> norm_num [H, γ, m] <;> linarith only [rt, cube]

private theorem residual (j : ℕ) : y + γ • H y - center j = y - center (j+1) := by
  simp only [center, Nat.cast_add, Nat.cast_one, add_mul, one_mul, add_smul]
  abel

private theorem cancel : step (center 3) y = 0 := by
  rw [step, η, residual, center, mul_smul, displacement, y_eq]
  ext i
  fin_cases i <;> norm_num [x₀] <;> nlinarith [rt]

private theorem test (j : ℕ) :
    relative (center j) y ↔ ‖y - center (j+1)‖^2 ≤ (3/4 : ℝ)^2 * ‖y - center j‖^2 := by
  rw [relative, residual, σ, ← mul_pow]
  exact (sq_le_sq₀ (norm_nonneg _) (by positivity)).symm

theorem checks : δ < ‖H x₀‖ ∧ ¬ relative x₀ x₀ ∧ δ < ‖H y‖ ∧
    relative (center 0) y ∧ relative (center 1) y ∧ relative (center 2) y ∧
    ¬ relative (center 3) y ∧ step (center 3) y = 0 := by
  have hlo : 1414/1000 < (√2 : ℝ) := by nlinarith [rt, Real.sqrt_nonneg 2]
  have hhi : (√2 : ℝ) < 1415/1000 := by nlinarith [rt]
  have hx : δ < ‖H x₀‖ := by
    rw [δ, ← sq_lt_sq₀ (by norm_num) (norm_nonneg _), EuclideanSpace.real_norm_sq_eq,
      Fin.sum_univ_two]
    norm_num [H, x₀]
    nlinarith [sq_nonneg m]
  refine ⟨hx, ?_, ?_, ?_, ?_, ?_, ?_, cancel⟩
  · rw [relative, add_sub_cancel_left, sub_self, norm_zero, mul_zero, norm_smul]
    have hp : 0 < γ := by unfold γ; positivity
    exact not_le.mpr (mul_pos (norm_pos_iff.mpr hp.ne') ((by norm_num [δ] : 0 < δ).trans hx))
  · rw [δ, ← sq_lt_sq₀ (by norm_num) (norm_nonneg _), EuclideanSpace.real_norm_sq_eq,
      Fin.sum_univ_two, y_eq]
    norm_num [H]
    nlinarith [sq_nonneg (m * ((4+√2)/8))]
  all_goals
    rw [test]
    simp only [center, mul_smul, displacement]
    norm_num [EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two, y_eq, x₀]
    linarith only [rt, hlo, hhi]

end
end PPM.Cancellation
