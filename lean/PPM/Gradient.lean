import PPM.Geometry

/-! Gradient methods on the scaled proximal objective φ. -/

namespace PPM.Problem
open Applications.Proximal Real
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] (p : Problem E)

/-- In the units of Algorithm 1, the subproblem gradient equals the tested error. -/
theorem gradient_φ (x w : E) : HasGradientAt (p.φ x) (p.e x w) w := by
  have hq := (((hasFDerivAt_id (𝕜 := ℝ) w).sub_const x).norm_sq).mul_const (2:ℝ)⁻¹
  have hf := ((p.grad w).hasFDerivAt.const_mul p.γ).add hq
  rw [hasGradientAt_iff_hasFDerivAt]
  unfold φ
  simp only [div_eq_mul_inv]
  apply hf.congr_fderiv
  ext v
  simp [e, two_smul]
  ring

/-- GD contracts the squared distance by the square of the norm factor.
The upper and lower error estimates then give the residual envelope. -/
theorem gd (x : E) (w : ℕ → E)
    (step : ∀ i, w (i+1) = w i - (2/(p.γ*p.L+2)) • p.e x (w i)) (ℓ : ℕ) :
    let α := (p.γ*p.L/(p.γ*p.L+2))^2
    ‖w ℓ-p.prox x‖^2 ≤ α^ℓ*‖w 0-p.prox x‖^2 ∧
    ‖p.e x (w ℓ)‖^2 ≤ (1+p.γ*p.L)^2 * α^ℓ * ‖p.e x (w 0)‖^2 := by
  intro α
  have hγ := p.hγ
  have hL := p.hL
  have ha : 0 ≤ α := sq_nonneg _
  have he (v : E) : p.e x v = (v-p.prox x)+p.γ • (p.g v-p.g (p.prox x)) := by
    rw [e, smul_sub]
    linear_combination (norm := abel) p.prox_eq x
  have hd : ‖w ℓ-p.prox x‖^2 ≤ α^ℓ*‖w 0-p.prox x‖^2 := by
    induction ℓ with
    | zero => simp
    | succ i ih =>
      have hstep : w (i+1)-p.prox x = (w i-p.prox x) -
          (2*p.γ/(p.γ*p.L+2)) • (p.g (w i)-p.g (p.prox x)+p.γ⁻¹ • (w i-p.prox x)) := by
        rw [step, he]
        match_scalars
        all_goals field_simp
        all_goals ring
      rw [hstep, pow_succ' α i, mul_assoc]
      exact (gd_step _ _ hγ hL.le (gradient_bounds p.models hL.le _ _).1).trans
        (mul_le_mul_of_nonneg_left ih ha)
  refine ⟨hd, ?_⟩
  have h₀ : ‖w 0-p.prox x‖^2 ≤ ‖p.e x (w 0)‖^2 :=
    (le_add_of_nonneg_right (sq_nonneg _)).trans (p.components x (w 0)).2.2.2.2
  have hℓ : ‖p.e x (w ℓ)‖ ≤ (1+p.γ*p.L)*‖w ℓ-p.prox x‖ := by
    rw [he]
    apply (norm_add_le ..).trans
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hγ, add_mul, one_mul, mul_assoc]
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (p.lip _ _) hγ.le)
  apply (pow_le_pow_left₀ (norm_nonneg _) hℓ 2).trans
  rw [mul_pow, mul_assoc]
  exact mul_le_mul_of_nonneg_left (hd.trans (mul_le_mul_of_nonneg_left h₀ (pow_nonneg ha ℓ)))
    (sq_nonneg _)

/-- Momentum is reset at each solve. Rescaling the step by γ converts the
accelerated method for f + ‖·−x‖²/(2γ) into the method for φ. -/
theorem agd (x : E) (w prev : ℕ → E)
    (reset : prev 0 = w 0) (shift : ∀ i, prev (i+1) = w i)
    (step : ∀ i, let t := √(1+p.γ*p.L)
                 let y := w i + ((t-1)/(t+1)) • (w i-prev i)
                 w (i+1) = y - (1+p.γ*p.L)⁻¹ • p.e x y) (ℓ : ℕ) :
    ‖p.e x (w ℓ)‖^2 ≤ 2*(1+p.γ*p.L)*(1-1/√(1+p.γ*p.L))^ℓ * ‖p.e x (w 0)‖^2 := by
  have hγ := p.hγ
  have hL := p.hL
  have hscale (y : E) : (1+p.γ*p.L)⁻¹ • p.e x y =
      (p.L+1/p.γ)⁻¹ • (p.g y+p.γ⁻¹ • (y-x)) := by
    unfold e
    match_scalars
    all_goals field_simp
    all_goals ring
  have he (v : E) : p.e x v = p.γ • p.g v + v - x := by rw [e, add_comm]
  rw [he, he]
  apply accelerated_ppm p.models hL hγ w prev x (p.prox x) (p.prox_eq x) reset shift _ ℓ
  intro i
  simpa only [hscale] using step i

end PPM.Problem
