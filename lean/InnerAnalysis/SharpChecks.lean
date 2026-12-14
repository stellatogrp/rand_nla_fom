import InnerAnalysis.GraphStopping
import InnerAnalysis.Tightness
import InnerAnalysis.Deterministic
import Mathlib.Probability.Distributions.Geometric

/-! The scalar absolute-value example for sharp deterministic and random checks. -/
namespace GeneralInexactness.Inner
open MeasureTheory ProbabilityTheory Real Finset
noncomputable section

/-- The candidate used below has slope r in the subdifferential of r|·|. -/
theorem flat_face_graph {w r t : ℝ} (hw : r < w) (hr : 0 < r) (ht : 0 ≤ t) :
    let y := w-r+t*r
    ∀ v : ℝ, r*|y|+r*(v-y) ≤ r*|v| := by
  intro y v
  have hy : 0 ≤ y := add_nonneg (sub_nonneg.2 hw.le) (mul_nonneg ht hr.le)
  rw [abs_of_nonneg hy]
  linarith [mul_le_mul_of_nonneg_left (le_abs_self v) hr.le]

/-- On the positive face of ∂(r|·|), y=w-r+t r, d=r. The terminal test fails. -/
theorem flat_face_test {σ τ r t : ℝ} (hs : 0 < σ) (hs' : σ < 1)
    (hr : 0 < r) (hτ : τ < r) (ht : 0 ≤ t) (w : ℝ) :
    passes σ τ w (w-r+t*r) r ↔ t ≤ σ/(1+σ) := by
  unfold passes
  simp only [Real.norm_eq_abs,abs_of_pos hr,not_le.mpr hτ,false_or]
  rw [show r-(w-(w-r+t*r)) = t*r by ring, show w-(w-r+t*r) = (1-t)*r by ring,
    abs_mul,abs_mul,abs_of_nonneg ht,abs_of_pos hr,←mul_assoc, mul_le_mul_iff_left₀ hr,
    le_div_iff₀ (by linarith : 0 < 1+σ)]
  rcases le_total t 1 with h | h
  · rw [abs_of_nonneg (by linarith)]; constructor <;> intro h <;> linarith
  · rw [abs_of_nonpos (by linarith)]; constructor <;> intro ht <;>
      nlinarith [mul_nonneg (sub_nonneg.mpr hs'.le) (sub_nonneg.mpr h)]

/-- For a strictly failing initialization both the initial and subsequent checks
obey the exact ceiling test, including C₀>1 at the initial check. -/
theorem deterministic_exact_check {σ τ r α C t₀ : ℝ} (hs : 0 < σ) (hs' : σ < 1)
    (hr : 0 < r) (hτ : τ < r) (ha : 0 < α) (ha' : α < 1) (hC : 1 ≤ C)
    (ht : σ/(1+σ) < t₀) {s : ℕ} (hstride : 0 < s) (j : ℕ) (w : ℝ) :
    let t := if j = 0 then t₀ else √C*t₀*√α^(s*j)
    let β := C*(t₀/(σ/(1+σ)))^2
    passes σ τ w (w-r+t*r) r ↔ ⌈max (log β) 0 / (s*log (1/α))⌉₊ ≤ j := by
  intro t β
  let h := σ/(1+σ)
  have hh : 0 < h := div_pos hs (by linarith)
  have ht₀ : 0 < t₀ := hh.trans ht
  have hC' : 0 < C := by linarith
  let b := √C*t₀
  have hb : 0 < b := mul_pos (sqrt_pos.2 hC') ht₀
  have hroot : 1 ≤ √C := by simpa using sqrt_le_sqrt hC
  have hbig : h < b := ht.trans_le (le_mul_of_one_le_left ht₀.le hroot)
  have hz : 0 < h/b := div_pos hh hb
  have hβ : 1/(h/b)^2 = β := by
    dsimp [b,β,h]; rw [div_pow]; field_simp; nlinarith [sq_sqrt hC'.le]
  have hlog : 0 < log β := log_pos (by
    rw [← hβ, one_lt_div (sq_pos_of_pos hz)]
    have := (div_lt_one hb).2 hbig; nlinarith [mul_pos hz (sub_pos.2 this)])
  have H := InnerAnalysis.Tightness.quadratic_stop ha ha' hz hstride j
  rw [hβ, ← max_eq_left hlog.le] at H
  rw [flat_face_test hs hs' hr hτ (by dsimp [t]; split <;> positivity)]
  rw [← H,le_div_iff₀ hb]
  change t ≤ h ↔ _
  by_cases hj : j=0
  · subst j; simpa [t,hbig.not_ge] using ht
  · simp [t,hj,b,mul_comm]

private theorem geometric_survival {p : unitInterval} (hp : p ≠ 0) (j : ℕ) :
    (geometricMeasure p).real {n | j ≤ n} = (1-(p:ℝ))^j := by
  induction j with
  | zero => simp
  | succ k ih =>
    have hd : Disjoint ({k} : Set ℕ) {n | k+1 ≤ n} := by
      rw [Set.disjoint_singleton_left]; simp
    rw [show {n | k ≤ n} = {k} ∪ {n | k+1 ≤ n} by ext n; simp; omega,
      measureReal_union hd (Set.to_countable _).measurableSet, geometricMeasure_real_singleton hp] at ih
    rw [pow_succ]; linarith

/-- Start just above the threshold and solve exactly on the first successful
Bernoulli trial. At check j the step count exceeds j precisely when n≥s j. -/
theorem randomized_exact_check {p : unitInterval} (hp : p ≠ 0) {s : ℕ} (hs : 0 < s) :
    let q := (1-(p:ℝ))^s
    (∀ j : ℕ, (geometricMeasure p).real {n | j < n/s+1} = q^j) ∧
    (∫ n, (s:ℝ)*((n/s+1:ℕ):ℝ) ∂geometricMeasure p) = s/(1-q) := by
  intro q
  have tail j : (geometricMeasure p).real {n | j < n/s+1} = q^j := by
    rw [show {n : ℕ | j < n/s+1} = {n | s*j ≤ n} by
      ext n; simp only [Set.mem_setOf_eq, Nat.lt_succ_iff, Nat.le_div_iff_mul_le hs]; rw [Nat.mul_comm]]
    simpa [q,pow_mul] using geometric_survival hp (s*j)
  refine ⟨tail, ?_⟩
  have hp' : 0 < (p:ℝ) := by
    refine lt_of_le_of_ne p.2.1 ?_; intro h; apply hp; exact Subtype.ext h.symm
  have hq : 0 ≤ q := pow_nonneg (sub_nonneg.mpr p.2.2) _
  have hq' : q < 1 := pow_lt_one₀ (sub_nonneg.mpr p.2.2) (by linarith) hs.ne'
  have H := integral_tail_sum (geometricMeasure p) (fun n ↦ n/s+1) (measurable_of_countable _)
    (fun _ ↦ (1 : ℝ)) (fun _ ↦ zero_le_one) (by simpa only [one_mul,tail] using summable_geometric_of_lt_one hq hq')
  rw [integral_const_mul]
  simpa only [sum_const,card_range,nsmul_eq_mul,mul_one,one_mul,tail,tsum_geometric_of_lt_one hq hq',
    div_eq_mul_inv] using congrArg (fun x ↦ (s:ℝ)*x) H

/-- One may make the gap between the geometric mean and its upper bound any
positive number of blocks, while still failing the initial test. -/
theorem arbitrarily_sharp_mean {h q ε : ℝ} (hh : 0 < h) (hq : 0 < q) (hq' : q < 1)
    (hε : 0 < ε) : ∃ t > h, cutoff ((t/h)^2) q = ε := by
  let x := ε*(-log q)/2
  have hx : 0 < x := by dsimp [x]; exact div_pos (mul_pos hε (neg_pos.2 (log_neg hq hq'))) (by norm_num)
  refine ⟨h*exp x, lt_mul_of_one_lt_right hh (one_lt_exp_iff.2 hx), ?_⟩
  rw [cutoff, mul_div_cancel_left₀ _ hh.ne', log_pow, log_exp, max_eq_left (by positivity)]
  dsimp [x]; field_simp [ne_of_lt (log_neg hq hq')]

/-- On the small-σ branch, an exit at the relative threshold attains the
warm-start ratio D/(1+σ)². -/
theorem flat_face_warm_ratio {σ C t : ℝ} (hs : 0 < σ) (hc : 0 ≤ C) (ht : 0 ≤ t)
    (hbranch : 2*σ ≤ 3-4*σ^2) (hexit : t ≤ σ/(1+σ)) :
    C*((1+σ)/σ)^2*(1+t)^2 ≤ warmD σ C / (1+σ)^2 ∧
    C*((1+σ)/σ)^2*(1+σ/(1+σ))^2 = warmD σ C / (1+σ)^2 := by
  have H : C*((1+σ)/σ)^2*(1+σ/(1+σ))^2 = warmD σ C / (1+σ)^2 := by
    simp only [warmD,warmFactorSq,if_pos hbranch]; field_simp; ring
  refine ⟨?_,H⟩
  rw [← H]
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by linarith) (by linarith) 2) (by positivity)

/-- Before the first success the squared graph error stays at E₀; afterwards it
vanishes. The geometric law therefore meets the contraction assumption with equality. -/
theorem randomized_contraction {p : unitInterval} (hp : p ≠ 0) (E₀ : ℝ) (j : ℕ) :
    ∫ n, (if j ≤ n then E₀ else 0) ∂geometricMeasure p = (1-(p:ℝ))^j*E₀ := by
  classical
  rw [show (fun n : ℕ ↦ if j ≤ n then E₀ else 0) =
      ({n : ℕ | j ≤ n} : Set ℕ).indicator (fun _ ↦ E₀) by ext n; simp [Set.indicator_apply]]
  rw [integral_indicator (Set.to_countable _).measurableSet,setIntegral_const, smul_eq_mul,geometric_survival hp]

/-- A relative-only solve at the origin never passes despite squared-error contraction. -/
theorem relative_only_fixed_point {σ q : ℝ} (hs : σ < 1) (hq : 0 < q) (l : ℕ) :
    |q^l+q^l|^2 = (q^2)^l*4 ∧ σ*|q^l| < |q^l+q^l| := by
  have hp := pow_pos hq l
  rw [abs_of_pos hp,abs_of_pos (add_pos hp hp),← pow_mul, Nat.mul_comm, pow_mul]
  exact ⟨by ring, by linarith [mul_lt_mul_of_pos_right hs hp]⟩

end
end GeneralInexactness.Inner
