import PPM.Defs
import Applications.PaperSpecializations
import OuterConvergence.Basic

/-! Smooth convex proximal geometry for the PPM note. The objective is scaled
by γ, so its gradient is exactly the residual tested by Algorithm 1. -/

namespace PPM.Problem
open scoped InnerProductSpace
open Applications.Proximal OuterConvergence
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] (p : Problem E)

theorem models : Models p.f p.g 0 p.L :=
  models_of_convex_lipschitz_gradient p.convex p.grad p.lip

/-- A solution of the proximal equation attains the minimum uniquely. -/
private theorem growth {x w : E} (hw : p.γ • p.g w + w = x) (v : E) :
    p.φ x w + ‖v-w‖^2 / 2 ≤ p.φ x v := by
  have hc : ⟪p.g w,v-w⟫_ℝ ≤ p.f v-p.f w := by
    simpa [sub_nonneg] using (p.models w v).1
  have he : w-x = -(p.γ • p.g w) := by rw [← hw]; abel
  unfold φ
  rw [show v-x = v-w+(w-x) by abel,norm_add_sq_real,he,
    inner_neg_right,real_inner_smul_right,real_inner_comm (p.g w) (v-w)]
  linarith [mul_le_mul_of_nonneg_left hc p.hγ.le]

/-- Existence comes from the contraction of the inner GD map.
The quadratic growth estimate identifies its fixed point with the minimizer. -/
theorem prox_eq (x : E) : p.γ • p.g (p.prox x) + p.prox x = x := by
  obtain ⟨w, hw⟩ := Applications.PaperSpecializations.prox_point p.models p.hL p.hγ x
  have hm : ∃ v, ∀ y, p.φ x v ≤ p.φ x y :=
    ⟨w, fun y => (le_add_of_nonneg_right (by positivity)).trans (p.growth hw y)⟩
  have hbest : p.φ x (p.prox x) ≤ p.φ x w := by
    simpa only [prox, dif_pos hm] using hm.choose_spec w
  have heq : p.prox x = w := sub_eq_zero.mp (norm_eq_zero.mp
    (by nlinarith [p.growth hw (p.prox x), norm_nonneg (p.prox x - w)]))
  rw [heq, hw]

theorem prox_iff (x w : E) : p.prox x = w ↔ ∀ y, p.φ x w ≤ p.φ x y := by
  constructor
  · rintro rfl y
    exact (le_add_of_nonneg_right (by positivity)).trans (p.growth (p.prox_eq x) y)
  · intro h
    symm
    exact sub_eq_zero.mp (norm_eq_zero.mp (by
      nlinarith [p.growth (p.prox_eq x) w, h (p.prox x), norm_nonneg (w-p.prox x)]))

theorem graph (w : E) : p.prox (p.γ • p.g w + w) = w :=
  (p.prox_iff _ _).mpr fun y =>
    (le_add_of_nonneg_right (by positivity)).trans (p.growth (w := w) rfl y)

theorem firm : Firm p.prox := by
  have hr x : residual p.prox x = p.γ • p.g (p.prox x) :=
    sub_eq_iff_eq_add.mpr (p.prox_eq x).symm
  intro x y
  rw [hr, hr, ← smul_sub, real_inner_smul_right]
  exact mul_nonneg p.hγ.le (nonneg_of_mul_nonneg_right
    ((sq_nonneg _).trans (gradient_bounds p.models p.hL.le _ _).1) p.hL)

/-- The two firm maps and the graph identities of Lemma 1.1. -/
theorem components (x w : E) :
    FirmlyNonexpansive p.prox ∧ FirmlyNonexpansive p.R ∧
    p.prox (w + p.γ • p.g w) = w ∧ p.R (w + p.γ • p.g w) = p.γ • p.g w ∧
      ‖w-p.prox x‖^2 + ‖p.γ • p.g w-p.R x‖^2 ≤ ‖p.e x w‖^2 := by
  have he (x y : E) : x-y = (p.prox x-p.prox y)+(p.R x-p.R y) := by unfold R; abel
  have hmono x y : 0 ≤ ⟪p.prox x-p.prox y,p.R x-p.R y⟫_ℝ := p.firm x y
  refine ⟨?_, ?_, ?_⟩
  · intro x y
    rw [he x y, inner_add_right, real_inner_self_eq_norm_sq]
    exact le_add_of_nonneg_right (hmono _ _)
  · intro x y
    rw [he x y, inner_add_right, real_inner_self_eq_norm_sq, real_inner_comm]
    exact le_add_of_nonneg_left (hmono _ _)
  · have hJ : p.prox (w + p.γ • p.g w) = w := by rw [add_comm]; exact p.graph w
    have hR : p.R (w + p.γ • p.g w) = p.γ • p.g w := by rw [R, hJ, add_sub_cancel_left]
    refine ⟨hJ, hR, ?_⟩
    have hc := p.firm.components (w + p.γ • p.g w) x
    simpa only [hJ, R, OuterConvergence.residual, add_sub_cancel_left, e] using hc

/-- The proximal residual vanishes at every minimizer of f. -/
theorem distance (x : E) : ‖p.R x‖ ≤ Metric.infDist x p.minimizers := by
  apply (Metric.le_infDist (show p.minimizers.Nonempty from p.attained)).mpr
  intro u hu
  have hm : p.prox u = u := by
    apply (p.prox_iff u u).mpr
    intro y
    simp only [φ, sub_self, norm_zero, zero_pow (by decide : 2 ≠ 0), zero_div, add_zero]
    exact (mul_le_mul_of_nonneg_left (hu y) p.hγ.le).trans (le_add_of_nonneg_right (by positivity))
  simpa [R, OuterConvergence.residual, hm, dist_eq_norm] using p.firm.residual_le x u

/-- Relative-error bounds of Lemma 1.2. -/
theorem relative (σ : ℝ) (hσ : 0 ≤ σ) (hs : σ < 1) (x w : E)
    (ht : ‖p.e x w‖ ≤ σ * ‖w-x‖) :
    ((1-σ)*‖w-x‖ ≤ ‖p.R x‖ ∧ ‖p.R x‖ ≤ (1+σ)*‖w-x‖) ∧
    ((1-σ)*‖w-x‖ ≤ ‖p.γ • p.g w‖ ∧ ‖p.γ • p.g w‖ ≤ (1+σ)*‖w-x‖) ∧
    ‖p.e x w‖ ≤ σ/(1-σ)*‖p.R x‖ ∧ ‖p.γ • p.g w‖ ≤ ‖p.R x‖/(1-σ) ∧
    ‖p.R x‖ ≤ Metric.infDist x p.minimizers := by
  have he : p.γ • p.g w-(x-w) = p.e x w := by unfold e; abel
  have ha : Accepted p.prox σ x w (p.γ • p.g w) :=
    ⟨p.graph w, by rw [he, norm_sub_rev x w]; exact ht⟩
  obtain ⟨h₁,h₂,h₃,h₄⟩ := ha.bounds p.firm hσ hs
  rw [norm_sub_rev w x]
  refine ⟨h₁,h₂,?_,?_,p.distance x⟩
  · rw [div_mul_eq_mul_div,le_div_iff₀ (sub_pos.mpr hs),← he,mul_comm]
    exact h₃
  · rw [le_div_iff₀ (sub_pos.mpr hs),mul_comm]
    exact h₄

/-- The next solve reuses w. The residual drift is measured via prox x. -/
theorem warm (σ : ℝ) (hσ : 0 ≤ σ) (hs : σ < 1) (x w : E)
    (ht : ‖p.e x w‖ ≤ σ * ‖w-x‖) :
    ‖p.e (x - p.γ • p.g w) w‖ ≤ G σ * ‖p.R x‖ ∧
    ‖p.R (x - p.γ • p.g w)‖ ≤ H σ * ‖p.R x‖ := by
  obtain ⟨he,hd,-⟩ := (p.relative σ hσ hs x w ht).2.2
  have hp := sub_pos.mpr hs
  constructor
  · rw [show p.e (x-p.γ • p.g w) w = p.e x w + p.γ • p.g w by unfold e; abel]
    exact (norm_add_le ..).trans ((add_le_add he hd).trans_eq (by unfold G; ring))
  · have hc := (p.components x w).2.2.2.2
    have hb : ‖p.γ • p.g w-p.R x‖ ≤ ‖p.e x w‖ := by
      nlinarith [sq_nonneg ‖w-p.prox x‖, norm_nonneg (p.e x w)]
    have hr : ‖p.R (p.prox x)‖ ≤ ‖p.R x‖ := by
      have hi : ‖p.prox x-p.prox (p.prox x)‖^2 ≤ ‖x-p.prox x‖^2 :=
        (le_add_of_nonneg_right (sq_nonneg _)).trans (p.firm.components x (p.prox x))
      exact (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp hi
    have htri : ‖p.R (x-p.γ • p.g w)‖ - ‖p.R (p.prox x)‖ ≤ ‖x-p.γ • p.g w-p.prox x‖ :=
      (norm_sub_norm_le ..).trans (p.firm.residual_le _ _)
    rw [show x-p.γ • p.g w-p.prox x = -(p.γ • p.g w-p.R x) by unfold R; abel, norm_neg] at htri
    exact (sub_le_iff_le_add.mp (htri.trans (hb.trans he))).trans
      ((add_le_add le_rfl hr).trans_eq (by unfold H; field_simp; ring))

end PPM.Problem
