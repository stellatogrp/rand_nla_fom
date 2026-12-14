import Mathlib

/-! The centered geometric exponential moment in thm:total-inner-work-concentration. -/
namespace InnerAnalysis
open Real Set
noncomputable section

private lemma exp_variance {x : ℝ} (hx : 0 < x) : x^2 * exp x ≤ (exp x - 1)^2 := by
  have h := self_le_sinh_iff.mpr (show 0 ≤ x/2 by linarith)
  rw [sinh_eq, exp_neg] at h
  have he : exp x = exp (x/2)^2 := by rw [← exp_nat_mul]; congr 1; push_cast; ring
  have h' : x * exp (x/2) ≤ exp x - 1 := by
    rw [he]
    have := mul_le_mul_of_nonneg_right h (exp_pos (x/2)).le
    field_simp at this ⊢
    linarith
  have := pow_le_pow_left₀ (by positivity) h' 2
  simpa [mul_pow, ← he] using this

private abbrev geomMean (x : ℝ) := exp x / (exp x-1)

private lemma geometric_slope :
    MonotoneOn (fun x => geomMean x - 1/x) (Ioi 0) := by
  let D (x : ℝ) := 1/x^2 - exp x/(exp x-1)^2
  have hd (x : ℝ) (hx : 0 < x) : HasDerivAt (fun y => geomMean y - 1/y) (D x) x := by
    have he : 0 < exp x - 1 := sub_pos.mpr (one_lt_exp_iff.mpr hx)
    convert! (((hasDerivAt_exp x).div ((hasDerivAt_exp x).sub_const 1) he.ne').sub
      ((hasDerivAt_const x (1:ℝ)).div (hasDerivAt_id x) hx.ne')) using 1
    all_goals first | rfl | (simp [D, id]; field_simp; ring)
  apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ioi 0)
    (fun x hx => (hd x hx).continuousAt.continuousWithinAt)
    (fun x hx => (hd x (interior_subset hx)).hasDerivWithinAt)
  intro x hx
  have hx' : 0 < x := interior_subset hx
  exact sub_nonneg.mpr ((div_le_div_iff₀ (sq_pos_of_pos (sub_pos.mpr (one_lt_exp_iff.mpr hx')))
    (sq_pos_of_pos hx')).2 (by linarith only [exp_variance hx']))

/-- With x=s·log(1/α), t=sθ, the right side is the paper's Ψ(θ). -/
theorem geometric_centered_log {x t : ℝ} (ht : 0 ≤ t) (htx : t < x) :
    log (exp x - 1) - log (exp (x-t) - 1) - t*geomMean x ≤ t^2/(2*x*(x-t)) := by
  have hx := ht.trans_lt htx
  let gap := fun u => u^2/(2*x*(x-u)) - (log (exp x-1) - log (exp (x-u)-1) - u*geomMean x)
  let D := fun u => u*(2*x-u)/(2*x*(x-u)^2) - (geomMean (x-u) - geomMean x)
  have hd (u : ℝ) (hu : u < x) : HasDerivAt gap (D u) u := by
    have hp := sub_pos.mpr hu
    have he : 0 < exp (x-u)-1 := sub_pos.mpr (one_lt_exp_iff.mpr hp)
    have hi := hasDerivAt_id u
    have hr := hi.const_sub x
    have hl := ((hr.exp).sub_const 1).log he.ne'
    convert! ((hi.pow 2).div (hr.const_mul (2*x)) (by positivity)).sub
      ((hl.const_sub (log (exp x-1))).sub (hi.mul_const (geomMean x))) using 1
    all_goals first | rfl | (simp [D, Pi.pow_apply, id]; field_simp; ring)
  have hmono : MonotoneOn gap (Icc 0 t) := by
    apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 t)
      (fun u hu => (hd u (hu.2.trans_lt htx)).continuousAt.continuousWithinAt)
      (fun u hu => (hd u ((interior_subset hu).2.trans_lt htx)).hasDerivWithinAt)
    intro u hu
    obtain ⟨hu0, hut⟩ := interior_subset hu
    have hp : 0 < x-u := sub_pos.mpr (hut.trans_lt htx)
    have hm := geometric_slope hp hx (by linarith : x-u ≤ x)
    change geomMean (x-u)-1/(x-u) ≤ geomMean x-1/x at hm
    apply sub_nonneg.mpr
    calc geomMean (x-u)-geomMean x ≤ 1/(x-u)-1/x := by linarith
         _ ≤ u*(2*x-u)/(2*x*(x-u)^2) := by
           field_simp
           nlinarith [sq_nonneg u, mul_nonneg (sq_nonneg u) hp.le]
  have hg := hmono (left_mem_Icc.mpr ht) (right_mem_Icc.mpr ht) ht
  simpa [gap, sub_nonneg] using hg

/-- Multiplicative form for direct use with the stride tail bound. -/
theorem geometric_centered_mgf {a s θ : ℝ} (ha : 0 < a) (hs : 0 < s) (ht : 0 ≤ θ) (hta : θ < a) :
    (1-exp (-(s*a)))*exp (s*θ)/(1-exp (-(s*a))*exp (s*θ)) ≤
    exp (s*θ/(1-exp (-(s*a))) + θ^2/(2*a*(a-θ))) := by
  let x := s*a
  let t := s*θ
  have hx : 0 < x := mul_pos hs ha
  have htx : t < x := mul_lt_mul_of_pos_left hta hs
  have h := geometric_centered_log (mul_nonneg hs.le ht) htx
  have he : 0 < exp x-1 := sub_pos.mpr (one_lt_exp_iff.mpr hx)
  have he' : 0 < exp (x-t)-1 := sub_pos.mpr (one_lt_exp_iff.mpr (sub_pos.mpr htx))
  have hid : (1-exp (-x))*exp t/(1-exp (-x)*exp t) = (exp x-1)/(exp (x-t)-1) := by
    rw [exp_neg, exp_sub]
    have hdiff : exp x ≠ exp t := ne_of_gt (exp_lt_exp.mpr htx)
    field_simp
  change (1-exp (-x))*exp t/(1-exp (-x)*exp t) ≤ exp (t/(1-exp (-x)) + _)
  rw [hid, ← log_le_log_iff (div_pos he he') (exp_pos _), log_div he.ne' he'.ne', log_exp]
  have hm : t/(1-exp (-x)) = t*geomMean x := by rw [exp_neg]; dsimp [geomMean]; field_simp
  have hv : t^2/(2*x*(x-t)) = θ^2/(2*a*(a-θ)) := by dsimp [t,x]; field_simp
  rw [hm, ← hv]
  linarith

end
end InnerAnalysis
