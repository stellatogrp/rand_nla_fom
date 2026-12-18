import PPM.CancellationDefs

/-! The quadratic in `ex:gd-cancellation` satisfies the smooth convex hypotheses. -/
namespace PPM.Cancellation

private theorem m_bounds : 0 < m ∧ m < 1 := by
  have hs := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)
  unfold m
  constructor <;> nlinarith [Real.sqrt_nonneg 2]

private theorem convex_f : ConvexOn ℝ Set.univ f := by
  refine ⟨convex_univ, ?_⟩
  intro x _ y _ a b ha hb hab
  simp only [f, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
  have hm := m_bounds.1
  have h : 0 ≤ a*b*(m*(x 0-y 0)^2+(x 1-y 1)^2) := by positivity
  rw [show b = 1-a by linarith] at h ⊢
  linarith only [h]

private theorem grad_f (x : V) : HasGradientAt f (H x) x := by
  have hp (i : Fin 2) := (EuclideanSpace.proj (𝕜 := ℝ) i).hasFDerivAt (x := x)
  have h := ((((hp 0).pow 2).const_mul m).add ((hp 1).pow 2)).mul_const (2 : ℝ)⁻¹
  rw [hasGradientAt_iff_hasFDerivAt]
  unfold f
  simp only [div_eq_mul_inv]
  apply h.congr_fderiv
  ext v
  simp [H, PiLp.inner_apply, Fin.sum_univ_two]
  ring

private theorem lip_H (x y : V) : ‖H x - H y‖ ≤ 1 * ‖x-y‖ := by
  rw [one_mul, ← sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)]
  simp [EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two, H, ← mul_sub, mul_pow]
  nlinarith [mul_nonneg (sub_nonneg.mpr (pow_le_one₀ m_bounds.1.le m_bounds.2.le
    (n := 2))) (sq_nonneg (x 0 - y 0))]

noncomputable def problem : Problem V where
  f := f
  g := H
  L := 1
  γ := γ
  hL := zero_lt_one
  hγ := by unfold γ; positivity
  convex := convex_f
  grad := grad_f
  lip := lip_H
  attained := by
    refine ⟨0, fun y => ?_⟩
    have hm := m_bounds.1
    simp [f]
    positivity

end PPM.Cancellation
