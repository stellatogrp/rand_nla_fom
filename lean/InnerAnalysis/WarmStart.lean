import Paper.ApplicationPrimitives
import OuterConvergence.Basic

/-! Sharp warm-start estimates. Polynomial branch tests for G² avoid square roots
in the breakpoints. R, a, b denote the residual, point error and slope error. -/
namespace GeneralInexactness.Inner
open OuterConvergence
open scoped RealInnerProductSpace

theorem warm_breakpoints {σ : ℝ} (hs : 0 ≤ σ) :
    (2*σ ≤ 3-4*σ^2 ↔ σ ≤ (Real.sqrt 13-1)/4) ∧
    (2*σ*(1-σ) ≤ 3-4*σ^2 ↔ σ ≤ (Real.sqrt 7-1)/2) := by
  constructor
  · conv_rhs => rw [le_div_iff₀ (by norm_num : (0:ℝ)<4), le_sub_iff_add_le,Real.le_sqrt (by positivity) (by norm_num)]
    constructor <;> intro h <;> nlinarith
  · conv_rhs => rw [le_div_iff₀ (by norm_num : (0:ℝ)<2), le_sub_iff_add_le,Real.le_sqrt (by positivity) (by norm_num)]
    constructor <;> intro h <;> nlinarith

theorem quadratic_max {σ r t : ℝ} (hs : 0 < σ) (hs' : σ < 1)
    (hr : 0 ≤ r) (ht : r ≤ t) (hu : (1-σ)*t ≤ r) :
    4*r^2 + 4*σ*r*t - (3-4*σ^2)*t^2 ≤ warmFactorSq σ * r^2 := by
  unfold warmFactorSq
  split_ifs with h₁ h₂
  · have hb : 0 ≤ 3-4*σ^2 := by linarith
    have h : 4*σ*r ≤ (3-4*σ^2)*(t+r) := by
      nlinarith [mul_le_mul_of_nonneg_right h₁ hr, mul_nonneg hb (sub_nonneg.2 ht)]
    nlinarith [mul_nonneg (sub_nonneg.2 ht) (sub_nonneg.2 h)]
  · have hb : 0 < 3-4*σ^2 := lt_of_lt_of_le (by positivity : 0 < 2*σ*(1-σ)) h₂
    rw [div_mul_eq_mul_div, le_div_iff₀ hb]
    nlinarith [sq_nonneg ((3-4*σ^2)*t-2*σ*r)]
  · have hp : 0 < 1-σ := by linarith
    let u := r/(1-σ)
    have htu : t ≤ u := (le_div_iff₀ hp).2 (by linarith)
    have hur : u*(1-σ) = r := div_mul_cancel₀ _ hp.ne'
    have hbu : (3-4*σ^2)*u ≤ 2*σ*r := by
      have H := mul_le_mul_of_nonneg_right (le_of_not_ge h₂) (show 0 ≤ u by positivity)
      nlinarith [congrArg (fun x ↦ 2*σ*x) hur]
    have ht' : 0 ≤ t := hr.trans ht
    have h : (3-4*σ^2)*(t+u) ≤ 4*σ*r := by
      by_cases hb : 0 ≤ 3-4*σ^2
      · nlinarith [mul_le_mul_of_nonneg_left htu hb]
      · exact le_trans (mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith))
          (by positivity)
    calc
      _ ≤ 4*r^2+4*σ*r*u-(3-4*σ^2)*u^2 := by
        nlinarith [mul_nonneg (sub_nonneg.2 htu) (sub_nonneg.2 h)]
      _ = _ := by dsimp [u]; field_simp; ring

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
private theorem warm_quadratic (R a b : E) {σ : ℝ} (hs : 0 < σ)
    (hab : 0 ≤ ⟪a,b⟫) (hrel : ‖a+b‖ ≤ σ*‖R-a‖) :
    ‖R + a + b + b‖^2 ≤ 4*‖R‖^2+4*‖R‖*‖a+b‖-(3-4*σ^2)*(‖a+b‖/σ)^2 := by
  have hdist : ‖b-a‖ ≤ ‖a+b‖ := by
    have H := norm_sub_sq_real b a
    rw [real_inner_comm a b] at H
    nlinarith [norm_add_sq_real a b, norm_nonneg (a+b)]
  have hc := (real_inner_le_norm R (b-a)).trans (mul_le_mul_of_nonneg_left hdist (norm_nonneg _))
  rw [inner_sub_right] at hc
  have ht := pow_le_pow_left₀ (by positivity : 0 ≤ ‖a+b‖/σ) ((div_le_iff₀ hs).2 (by linarith : ‖a+b‖ ≤ ‖R-a‖*σ)) 2
  rw [norm_sub_sq_real] at ht
  have he : σ^2*(‖a+b‖/σ)^2 = ‖a+b‖^2 := by field_simp
  simp only [norm_add_sq_real, inner_add_left, real_inner_self_eq_norm_sq] at he ⊢
  nlinarith

/-- Warm residual of the previous graph pair at the new outer point. -/
theorem warm_start (R a b : E) {σ : ℝ} (hs : 0 < σ) (hs' : σ < 1)
    (hab : 0 ≤ ⟪a,b⟫) (hrel : ‖a+b‖ ≤ σ*‖R-a‖) :
    ‖R + a + b + b‖ ^ 2 ≤ warmFactorSq σ * ‖R‖^2 := by
  have hcomponent : ‖a‖ ≤ ‖a+b‖ ∧ ‖b‖ ≤ ‖a+b‖ := by
    constructor <;> nlinarith [norm_add_sq_real a b, sq_nonneg ‖a‖, sq_nonneg ‖b‖, norm_nonneg (a+b)]
  have he := hrel.trans (mul_le_mul_of_nonneg_left (norm_sub_le R a) hs.le)
  have ht : (1-σ)*(‖a+b‖/σ) ≤ ‖R‖ := by
    rw [← mul_div_assoc, div_le_iff₀ hs]
    nlinarith [mul_le_mul_of_nonneg_left hcomponent.1 hs.le]
  by_cases hsmall : ‖a+b‖ ≤ σ*‖R‖
  · have hn : ‖R+a+b+b‖ ≤ (1+2*σ)*‖R‖ := by
      rw [show R+a+b+b = (R+(a+b))+b by abel]
      linarith [norm_add_le (R+(a+b)) b, norm_add_le R (a+b), hcomponent.2]
    have H := quadratic_max hs hs' (norm_nonneg R) (le_refl ‖R‖)
      (show (1-σ)*‖R‖ ≤ ‖R‖ by nlinarith [mul_nonneg hs.le (norm_nonneg R)])
    nlinarith [pow_le_pow_left₀ (norm_nonneg _) hn 2]
  · have H := quadratic_max hs hs' (norm_nonneg R) ((le_div_iff₀ hs).2 (by linarith)) ht
    rw [show 4*σ*‖R‖*(‖a+b‖/σ) = 4*‖R‖*‖a+b‖ by field_simp] at H
    exact (warm_quadratic R a b hs hab hrel).trans H

/-- Firm monotonicity at consecutive iterates gives the quadrature drift estimate. -/
theorem drift_quadrature (R R' b : E)
    (h : 0 ≤ ⟪-b-R', R'-R⟫) : ‖R'‖^2 ≤ ‖R‖^2+‖b‖^2 := by
  simp only [inner_sub_left, inner_neg_left, inner_sub_right, real_inner_self_eq_norm_sq] at h
  have hsq := sq_nonneg ‖R'-(R-b)‖
  rw [norm_sub_sq_real, norm_sub_sq_real, inner_sub_right, real_inner_comm R' b,
      real_inner_comm b R] at *
  linarith

/-- Squared form of Hσ = (1-σ²)^(-1/2). -/
theorem residual_drift (R R' a b : E) {σ : ℝ} (hs : 0 < σ) (hs' : σ < 1)
    (hab : 0 ≤ ⟪a,b⟫) (hrel : ‖a+b‖ ≤ σ*‖R-a‖)
    (h : 0 ≤ ⟪-b-R', R'-R⟫) : (1-σ^2)*‖R'‖^2 ≤ ‖R‖^2 := by
  have hσ : 0 ≤ 1-σ^2 := by nlinarith [mul_pos hs (sub_pos.2 hs')]
  have hm := hrel.trans (mul_le_mul_of_nonneg_left (norm_sub_le R a) hs.le)
  have hh := pow_le_pow_left₀ (norm_nonneg _) hm 2
  rw [norm_add_sq_real] at hh
  have hb : ‖b‖^2 ≤ σ^2*(‖a‖+‖R‖)^2-‖a‖^2 := by nlinarith
  nlinarith [mul_le_mul_of_nonneg_left hb hσ,
    mul_le_mul_of_nonneg_left (drift_quadrature R R' b h) hσ,
    sq_nonneg ((1-σ^2)*‖a‖-σ^2*‖R‖)]

/-- The constants of the warm-start lemma apply to each accepted graph pair. -/
theorem accepted_drift {J : E → E} {σ : ℝ} {w y d : E} (h : Accepted J σ w y d)
    (F : Firm J) (hs : 0 < σ) (hs' : σ < 1) :
    ‖d+y-(w-d)‖^2 ≤ warmFactorSq σ * ‖residual J w‖^2 ∧
    (1-σ^2)*‖residual J (w-d)‖^2 ≤ ‖residual J w‖^2 := by
  let R := residual J w
  let R' := residual J (w-d)
  let a := y-J w
  let b := d-R
  have hab : 0 ≤ ⟪a,b⟫ := by simpa [a,b,R,h.graph,OuterConvergence.residual] using F (d+y) w
  have rel : ‖a+b‖ ≤ σ*‖R-a‖ := by
    simpa only [show a+b = d-(w-y) by dsimp [R,a,b,OuterConvergence.residual]; abel,
      show R-a = w-y by dsimp [R,a,OuterConvergence.residual]; abel] using h.test
  have drift : 0 ≤ ⟪-b-R',R'-R⟫ := by
    rw [show -b-R' = J (w-d)-J w by dsimp [b,R',R,OuterConvergence.residual]; abel]
    exact F (w-d) w
  constructor
  · simpa only [show R+a+b+b = d+y-(w-d) by dsimp [R,a,b,OuterConvergence.residual]; abel] using
      warm_start R a b hs hs' hab rel
  · exact residual_drift R R' a b hs hs' hab rel drift

end GeneralInexactness.Inner
