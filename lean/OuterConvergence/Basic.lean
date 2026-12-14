import Mathlib
import OuterConvergence.Resolvent

/-! Outer convergence of the inexact proximal point method. Throughout, `d = γ • z`
is the scaled graph slope and `J` is the resolvent at stepsize `γ`. -/
namespace OuterConvergence

open scoped RealInnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

abbrev residual (J : E → E) (w : E) := w - J w
abbrev fixed (J : E → E) := {w | J w = w}

/-- Monotonicity of the graph of the scaled operator in resolvent coordinates. -/
def Firm (J : E → E) : Prop :=
  ∀ x y, 0 ≤ ⟪J x - J y, residual J x - residual J y⟫

/-- A candidate that passes the relative error test. -/
structure Accepted (J : E → E) (σ : ℝ) (w y d : E) : Prop where
  graph : J (d + y) = y
  test : ‖d - (w - y)‖ ≤ σ * ‖w - y‖

variable {J : E → E} {σ : ℝ} {w y d p : E}

/-- The graph reconstructed from an everywhere-defined firm resolvent (unit stepsize). -/
theorem Firm.maximal_graph (F : Firm J) :
    MaximalMonotoneGraph (fun y => {d | J (d+y) = y}) := by
  apply maximal_of_full_range (γ := 1) (by norm_num)
  · intro x y d v (hx : J (d+x) = x) (hy : J (v+y) = y)
    simpa only [residual, hx, hy, add_sub_cancel_right] using F (d+x) (v+y)
  · intro x
    refine ⟨J x, x-J x, ?_, ?_⟩
    · simp
    · rw [one_smul]; abel

theorem Firm.components (F : Firm J) (x v : E) :
    ‖J x - J v‖ ^ 2 + ‖residual J x - residual J v‖ ^ 2 ≤ ‖x - v‖ ^ 2 := by
  calc
    _ ≤ ‖(J x - J v) + (residual J x - residual J v)‖ ^ 2 := by
      rw [norm_add_sq_real]
      linarith [F x v]
    _ = _ := by congr 2; unfold residual; abel

theorem Firm.residual_le (F : Firm J) (x v : E) :
    ‖residual J x - residual J v‖ ≤ ‖x - v‖ := by
  nlinarith [F.components x v, sq_nonneg ‖J x - J v‖, norm_nonneg (x-v)]

theorem Firm.residual_le_infDist (F : Firm J) (hp : (fixed J).Nonempty) :
    ‖residual J w‖ ≤ Metric.infDist w (fixed J) := by
  apply (Metric.le_infDist hp).2
  intro p (hp : J p = p)
  simpa [residual, hp, dist_eq_norm] using F.residual_le w p

theorem graph_components (F : Firm J) (hg : J (d+y) = y) :
    residual J (d+y) = d ∧
      ‖y - J w‖ ^ 2 + ‖d - residual J w‖ ^ 2 ≤ ‖d - (w-y)‖ ^ 2 := by
  have hid : residual J (d+y) = d := by simp [residual, hg]
  refine ⟨hid, ?_⟩
  simpa only [hg, hid, show d+y-w = d-(w-y) by abel] using F.components (d+y) w

/-- The four relative bounds of the graph-pair lemma, in a denominator-free form. -/
theorem Accepted.bounds (h : Accepted J σ w y d) (F : Firm J) (hσ : 0 ≤ σ) (hs : σ < 1) :
    ((1-σ)*‖w-y‖ ≤ ‖residual J w‖ ∧ ‖residual J w‖ ≤ (1+σ)*‖w-y‖) ∧
    ((1-σ)*‖w-y‖ ≤ ‖d‖ ∧ ‖d‖ ≤ (1+σ)*‖w-y‖) ∧
    (1-σ)*‖d-(w-y)‖ ≤ σ*‖residual J w‖ ∧
    (1-σ)*‖d‖ ≤ ‖residual J w‖ := by
  have hc := (graph_components (w := w) F h.graph).2
  have hj : ‖y-J w‖ ≤ ‖d-(w-y)‖ := by
    nlinarith [sq_nonneg ‖d-residual J w‖, norm_nonneg (d-(w-y))]
  have hd : ‖d-residual J w‖ ≤ ‖d-(w-y)‖ := by
    nlinarith [sq_nonneg ‖y-J w‖, norm_nonneg (d-(w-y))]
  have hr := abs_norm_sub_norm_le (residual J w) (w-y)
  rw [show residual J w - (w-y) = y-J w by unfold residual; abel] at hr
  have hr' := abs_le.mp (hr.trans (hj.trans h.test))
  have hd' := abs_le.mp ((abs_norm_sub_norm_le d (w-y)).trans h.test)
  have hlow : (1-σ)*‖w-y‖ ≤ ‖residual J w‖ := by linarith [hr'.1]
  have hu : ‖d‖ - ‖residual J w‖ ≤ ‖d-(w-y)‖ := (norm_sub_norm_le ..).trans hd
  refine ⟨⟨hlow, by linarith [hr'.2]⟩, ⟨by linarith [hd'.1], by linarith [hd'.2]⟩, ?_, ?_⟩
  · nlinarith [mul_le_mul_of_nonneg_left h.test (sub_nonneg.mpr hs.le),
      mul_le_mul_of_nonneg_left hlow hσ]
  · nlinarith [mul_le_mul_of_nonneg_left (hu.trans h.test) (sub_nonneg.mpr hs.le),
      mul_le_mul_of_nonneg_left hlow hσ]

/-- Fejér decrease before imposing the relative error inequality. -/
theorem graph_decrease (F : Firm J) (hg : J (d+y) = y) (hp : p ∈ fixed J) :
    ‖w-d-p‖^2 ≤ ‖w-p‖^2 - ‖w-y‖^2 + ‖d-(w-y)‖^2 := by
  have hmono := F (d+y) p
  change J p = p at hp
  simp [residual, hg, hp] at hmono
  rw [show w-d-p = (w-p)-d by abel, norm_sub_sq_real (w-p) d,
    norm_sub_sq_real d (w-y), real_inner_comm (w-y) d]
  simp only [inner_sub_left] at hmono ⊢
  linarith

/-- Common descent estimate for the scaled update and the fixed point residual. -/
theorem Accepted.decrease (h : Accepted J σ w y d) (F : Firm J)
    (hσ : 0 ≤ σ) (hσ' : σ < 1) (hp : p ∈ fixed J) {r : ℝ}
    (hr : 0 ≤ r) (hr' : r ≤ (1+σ)*‖w-y‖) :
    ‖w-d-p‖^2 + (1-σ)/(1+σ)*r^2 ≤ ‖w-p‖^2 := by
  have hpos : 0 < 1+σ := by linarith
  have he := pow_le_pow_left₀ (norm_nonneg _) h.test 2
  have hs := pow_le_pow_left₀ hr hr' 2
  have hb : (1-σ)/(1+σ)*r^2 ≤ (1-σ^2)*‖w-y‖^2 := by
    rw [div_mul_eq_mul_div, div_le_iff₀ hpos]
    nlinarith [mul_le_mul_of_nonneg_left hs (show 0 ≤ 1-σ by linarith)]
  linarith [graph_decrease (w := w) F h.graph hp, show ‖d-(w-y)‖^2 ≤ σ^2*‖w-y‖^2 by simpa [mul_pow] using he]

end OuterConvergence
