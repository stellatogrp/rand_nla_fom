import Mathlib
import OuterConvergence.Resolvent
import InnerAnalysis.Accounting

/-! The quadratic and skew examples of Appendix A. The complex plane represents real ℝ². -/
namespace InnerAnalysis.Tightness
open Real
open scoped ComplexConjugate InnerProductSpace
noncomputable section

theorem quadratic_strong (μ : ℝ) :
    StrongConvexOn Set.univ μ (fun y : ℝ => μ/2*y^2) := by
  apply strongConvexOn_iff_convex.mpr
  simpa [Real.norm_eq_abs, sq_abs] using (convexOn_const (c := (0:ℝ)) (convex_univ : Convex ℝ (Set.univ : Set ℝ)))

theorem quadratic_gradient (μ y : ℝ) :
    HasDerivAt (fun t : ℝ => μ/2*t^2) (μ*y) y := by
  convert! ((hasDerivAt_id y).pow 2).const_mul (μ/2) using 1
  simp; ring

/-- A gradient step on μ y²/2 + (y-w)²/2 multiplies the graph residual by q. -/
theorem quadratic_step {μ : ℝ} (hμ : 0 < μ) (q w y : ℝ) :
    (1+μ)*(y - (1-q)/(1+μ)*((1+μ)*y-w)) - w = q*((1+μ)*y-w) := by
  field_simp; ring

/-- At w=1 the warm-start example accepts z=1 and updates to zero without an inner step. -/
theorem quadratic_first {σ δ : ℝ} (hσ : 0 < σ) (hδ : δ < 1) :
    let μ := 1 + 1/σ
    let y := 1/μ
    μ*y = 1 ∧ δ < μ*y ∧ |μ*y+y-1| = σ*|y-1| ∧ 1-μ*y = 0 := by
  intro μ y
  have hm : 1 < μ := by dsimp [μ]; linarith [one_div_pos.mpr hσ]
  have hy : μ*y = 1 := by dsimp [y]; field_simp
  have hy' : y ≤ 1 := (div_le_one (by linarith : 0 < μ)).2 hm.le
  rw [hy, abs_of_nonpos (sub_nonpos.mpr hy')]
  simp only [add_sub_cancel_left, sub_self, and_true, true_and]
  refine ⟨hδ, ?_⟩
  rw [abs_of_pos (one_div_pos.mpr (by linarith : 0 < μ))]
  dsimp [y, μ]; field_simp; ring

/-- Second solve at w=0. Every finite relative test fails and the terminal slope is q^l. -/
theorem quadratic_second {σ q : ℝ} (hσ : 0 < σ) (hs : σ < 1) (hq : 0 < q) (l : ℕ) :
    let μ := 1 + 1/σ
    let y := q^l/μ
    μ*y = q^l ∧ σ*|y| < |μ*y+y| ∧
      y - (1-q)/(1+μ)*((1+μ)*y) = q^(l+1)/μ := by
  intro μ y
  have hm : 0 < μ := by dsimp [μ]; positivity
  have hy : 0 < y := div_pos (pow_pos hq _) hm
  have hz : μ*y = q^l := by dsimp [y]; field_simp
  refine ⟨hz, ?_, ?_⟩
  · rw [abs_of_pos hy, abs_of_pos (by positivity)]
    nlinarith [mul_lt_mul_of_pos_right hs hy, mul_pos hm hy]
  · dsimp [y]; rw [pow_succ]; field_simp; ring

/-- The natural ceiling is precisely the first passing stride, including at an exact tie. -/
theorem quadratic_stop {α δ : ℝ} {s : ℕ} (ha : 0 < α) (ha' : α < 1) (hd : 0 < δ)
    (hs : 0 < s) (j : ℕ) :
    √α ^ (s*j) ≤ δ ↔ ⌈log (1/δ^2) / (s * log (1/α))⌉₊ ≤ j := by
  have hsq : √α^(s*j) ≤ δ ↔ α^(s*j) ≤ δ^2 := by
    have he : (√α^(s*j))^2 = α^(s*j) := by rw [← pow_mul, Nat.mul_comm (s*j), pow_mul, sq_sqrt ha.le]
    rw [← he]
    exact (sq_le_sq₀ (pow_nonneg (sqrt_nonneg α) _) hd.le).symm
  rw [hsq, ← log_le_log_iff (pow_pos ha _) (sq_pos_of_pos hd), log_pow, Nat.ceil_le,
    div_le_iff₀ (mul_pos (by exact_mod_cast hs) (log_pos ((one_lt_div ha).2 ha')))]
  simp only [one_div, log_inv, Nat.cast_mul]
  constructor <;> intro h <;> linarith only [h]

/-- The logarithmic cold-start and endpoint terms combine exactly on this example. -/
theorem quadratic_endpoint {r δ : ℝ} (hr : 0 < r) (hr' : r ≤ 1) (hd : 0 < δ) (hd' : δ ≤ 1) :
    max 0 (log (1/max (r^2) (δ^2))) + log (max (r^2) (δ^2)/δ^2) = log (1/δ^2) := by
  let m := max (r^2) (δ^2)
  have hm : 0 < m := lt_of_lt_of_le (sq_pos_of_pos hd) (le_max_right ..)
  have hm' : m ≤ 1 := max_le (by nlinarith) (by nlinarith)
  change max 0 (log (1/m)) + log (m/δ^2) = _
  rw [max_eq_right (log_nonneg ((one_le_div hm).2 hm')), ← log_mul (by positivity) (by positivity)]
  congr 1; field_simp

/-- The additive overhead introduced by the final stride is uniformly less than s. -/
theorem final_stride_overhead {s T : ℝ} (hs : 0 < s) (hT : 0 ≤ T) :
    T ≤ s*⌈T/s⌉₊ ∧ s*⌈T/s⌉₊ < T+s := by
  have hl := (div_le_iff₀ hs).mp (Nat.le_ceil (T/s))
  have hu := mul_lt_mul_of_pos_right (Nat.ceil_lt_add_one (div_nonneg hT hs.le)) hs
  rw [add_mul, div_mul_cancel₀ _ hs.ne', one_mul] at hu
  simpa [mul_comm] using And.intro hl hu

/-- On the second solve the very first passing check is the logarithmic work bound. -/
theorem quadratic_first_passing {σ α δ : ℝ} {s : ℕ} (hσ : 0 < σ) (hs' : σ < 1)
    (ha : 0 < α) (ha' : α < 1) (hd : 0 < δ) (hs : 0 < s) :
    let μ := 1+1/σ
    let y := fun j : ℕ => √α^(s*j)/μ
    IsLeast {j | |μ*y j| ≤ δ ∨ |μ*y j+y j| ≤ σ*|y j|} ⌈log (1/δ^2)/(s*log (1/α))⌉₊ := by
  intro μ y
  have test j : (|μ*y j| ≤ δ ∨ |μ*y j+y j| ≤ σ*|y j|) ↔
      ⌈log (1/δ^2)/(s*log (1/α))⌉₊ ≤ j := by
    obtain ⟨hz, hfail, _⟩ := quadratic_second hσ hs' (sqrt_pos.2 ha) (s*j)
    change μ*y j = _ at hz
    change σ*|y j| < |μ*y j+y j| at hfail
    rw [or_iff_left (not_le.mpr hfail), hz, abs_of_nonneg (pow_nonneg (sqrt_nonneg _) _)]
    exact quadratic_stop ha ha' hd hs j
  exact ⟨(test _).2 le_rfl, fun j hj => (test j).1 hj⟩

/-- Rotation by a right angle with slope 2δ and its exact resolvent. -/
def skew (δ : ℝ) (z : ℂ) := (2*δ : ℝ) * Complex.I * z
def skewJ (δ : ℝ) (w : ℂ) := w / (1 + (2*δ : ℝ) * Complex.I)

private theorem denom_ne (δ : ℝ) : (1 + (2*δ : ℝ) * Complex.I : ℂ) ≠ 0 := by
  intro h
  have := congrArg Complex.re h
  simp at this

theorem skew_resolves (δ : ℝ) (w : ℂ) : skewJ δ w + skew δ (skewJ δ w) = w := by
  unfold skewJ skew
  rw [← one_add_mul, mul_div_cancel₀ _ (denom_ne δ)]

theorem skew_maximal (δ : ℝ) :
    OuterConvergence.MaximalMonotoneGraph (fun z => {skew δ z}) := by
  apply OuterConvergence.maximal_of_full_range (γ := 1) zero_lt_one
  · rintro x y _ _ (rfl : _ = _) (rfl : _ = _)
    rw [show skew δ x - skew δ y = (2*δ : ℝ) * Complex.I * (x-y) by unfold skew; ring]
    rw [real_inner_eq_re_inner ℂ]
    simp
    ring_nf
    exact le_rfl
  · exact fun w => ⟨skewJ δ w, skew δ (skewJ δ w), rfl, by simpa using (skew_resolves δ w).symm⟩

private theorem denom_normSq (δ : ℝ) :
    Complex.normSq (1 + (2*δ : ℝ)*Complex.I) = 1+4*δ^2 := by
  simp [Complex.normSq_apply, Complex.add_re, Complex.add_im]; ring

theorem skew_initial_distance {δ : ℝ} (hd : 0 < δ) :
    Metric.infDist (1:ℂ) {z | skew δ z = 0} = 1 := by
  have h : {z | skew δ z = 0} = ({0} : Set ℂ) := by
    ext z
    simp [skew, ne_of_gt hd]
  rw [h, Metric.infDist_singleton]; simp

/-- The exact trajectory starts at 1. Index n counts inner calls, one per outer solve. -/
def orbit (δ : ℝ) (n : ℕ) : ℂ := (skewJ δ 1)^n

theorem orbit_step (δ : ℝ) (n : ℕ) : orbit δ (n+1) = skewJ δ (orbit δ n) := by
  simp [orbit, skewJ, pow_succ, div_eq_mul_inv]

theorem skew_residual (δ : ℝ) (n : ℕ) :
    ‖skew δ (orbit δ n)‖^2 = 4*δ^2/(1+4*δ^2)^n := by
  rw [Complex.sq_norm, skew, Complex.normSq_mul, Complex.normSq_mul, Complex.normSq_ofReal,
    Complex.normSq_I, orbit, map_pow Complex.normSq, skewJ, Complex.normSq_div, map_one, denom_normSq]
  rw [div_pow]; ring

/-- A warm pair with y=w and nonterminal slope fails both tests before the exact solve. -/
theorem skew_warm {δ : ℝ} {z : ℂ} (hz : δ < ‖z‖) (hd : 0 < δ) (σ : ℝ) (w : ℂ) :
    δ < ‖z‖ ∧ σ*‖w-w‖ < ‖z+w-w‖ := by simpa using And.intro hz (hd.trans hz)

/-- Exact stopping index for the skew construction and its two-sided accuracy bounds. -/
theorem skew_stop {δ : ℝ} (hd : 0 < δ) (n : ℕ) :
    ‖skew δ (orbit δ n)‖ ≤ δ ↔ ⌈log 4/log (1+4*δ^2)⌉₊ ≤ n := by
  have hx : 1 < 1+4*δ^2 := by nlinarith [sq_pos_of_pos hd]
  have hn : 0 < (1+4*δ^2)^n := by positivity
  rw [Nat.ceil_le, div_le_iff₀ (log_pos hx), ← log_pow,
    log_le_log_iff (by norm_num) hn]
  have he := (eq_div_iff hn.ne').mp (skew_residual δ n)
  constructor
  · intro h
    have hh := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (norm_nonneg _) h 2) hn.le
    exact le_of_mul_le_mul_left (a := δ^2) (by linarith only [hh, he]) (sq_pos_of_pos hd)
  · intro h
    apply (sq_le_sq₀ (norm_nonneg _) hd.le).mp
    rw [skew_residual, div_le_iff₀ hn]
    linarith only [mul_le_mul_of_nonneg_left h (sq_nonneg δ)]

theorem skew_work_bounds {δ : ℝ} (hd : 0 < δ) :
    let N := ⌈log 4/log (1+4*δ^2)⌉₊
    log 4/(4*δ^2) ≤ (N : ℝ) ∧ (N : ℝ) < log 4/(4*δ^2) + log 4 + 1 := by
  let x := 4*δ^2
  have hx : 0 < x := by dsimp [x]; positivity
  have he : 0 < log (1+x) := log_pos (by linarith)
  have h4 : 0 < log 4 := log_pos (by norm_num)
  have hu : log (1+x) ≤ x := by linarith [log_le_sub_one_of_pos (x := 1+x) (by positivity)]
  have hl : x/(1+x) ≤ log (1+x) := by
    convert one_sub_inv_le_log_of_pos (x := 1+x) (by positivity) using 1; field_simp; ring
  refine ⟨(div_le_div_of_nonneg_left h4.le he hu).trans (Nat.le_ceil _), ?_⟩
  have h := div_le_div_of_nonneg_left h4.le (div_pos hx (by positivity)) hl
  have h' : log 4/(x/(1+x)) = log 4/x + log 4 := by field_simp
  exact (Nat.ceil_lt_add_one (div_nonneg h4.le he.le)).trans_le (by linarith)

/-- The skew example is also Douglas–Rachford splitting for two lines. -/
theorem skew_two_lines (δ : ℝ) (w : ℂ) :
    let P := (ℝ ∙ (1:ℂ)).starProjection
    let Q := (ℝ ∙ (1-(2*δ:ℝ)*Complex.I : ℂ)).starProjection
    w-P w+Q (2 • P w-w) = skewJ δ w := by
  intro P Q
  have hp : P w = (w.re : ℂ) := by
    rw [Submodule.starProjection_singleton]
    simp [real_inner_eq_re_inner ℂ]
  rw [hp,Submodule.starProjection_singleton,skewJ]
  apply (eq_div_iff (denom_ne δ)).2
  have hn : ‖(1-(2*δ:ℝ)*Complex.I:ℂ)‖^2=1+4*δ^2 := by
    rw [Complex.sq_norm]
    simp [Complex.normSq_apply,Complex.mul_re,Complex.mul_im]; ring
  have hi : ⟪(1-(2*δ:ℝ)*Complex.I:ℂ),2 • (w.re:ℂ)-w⟫_ℝ = w.re+2*δ*w.im := by
    simp [real_inner_eq_re_inner ℂ,Complex.mul_re,Complex.mul_im]; ring
  rw [hn,hi]
  let k := (w.re+2*δ*w.im)/(1+4*δ^2)
  change (w-(w.re:ℂ)+k • (1-(2*δ:ℝ)*Complex.I))*(1+(2*δ:ℝ)*Complex.I) = w
  rw [Complex.real_smul]
  apply Complex.ext <;> simp [Complex.mul_re,Complex.mul_im]
  dsimp [k]; field_simp; ring

/-- Both logarithmic initialization terms remain bounded as δ varies in the
skew family. The clipped residual equals the exact residual for δ < 1/2. -/
theorem skew_initialization {δ σ : ℝ} (hd : 0 < δ) (hd' : δ < 1/2) (hs : 0 < σ) :
    let R := ‖(1:ℂ)-skewJ δ 1‖^2
    let r := max R (δ^2)
    let β := ((1+σ)/σ)^2*‖skew δ 1‖^2/r
    r/δ^2 = 4/(1+4*δ^2) ∧ r/δ^2 ≤ 4 ∧
      β = ((1+σ)/σ)^2*(1+4*δ^2) ∧ β ≤ 2*((1+σ)/σ)^2 := by
  intro R r β
  have h := skew_resolves δ 1
  have hi : R = 4*δ^2/(1+4*δ^2) := by
    change ‖(1:ℂ)-skewJ δ 1‖^2 = _
    rw [show (1:ℂ)-skewJ δ 1 = skew δ (skewJ δ 1) by linear_combination (norm := abel) -h]
    simpa only [orbit,pow_one] using skew_residual δ 1
  have hn : ‖skew δ 1‖^2 = 4*δ^2 := by simpa [orbit] using skew_residual δ 0
  have hden : 0 < 1+4*δ^2 := by positivity
  have hd₂ : 1+4*δ^2 ≤ 2 := by nlinarith [mul_nonneg (sub_nonneg.mpr hd'.le) (show 0 ≤ 1/2+δ by linarith)]
  have hr : r = R := max_eq_left (by rw [hi,le_div_iff₀ hden]; nlinarith [mul_le_mul_of_nonneg_left hd₂ (sq_nonneg δ)])
  have hc : r/δ^2=4/(1+4*δ^2) := by rw [hr,hi]; field_simp
  have hb : β=((1+σ)/σ)^2*(1+4*δ^2) := by dsimp only [β]; rw [hn,hr,hi]; field_simp
  refine ⟨hc,?_,hb,?_⟩
  · rw [hc,div_le_iff₀ hden]; nlinarith [sq_nonneg δ]
  · rw [hb]; nlinarith [mul_le_mul_of_nonneg_left hd₂ (sq_nonneg ((1+σ)/σ))]

/-- The upper work bound itself has order δ⁻² on this δ-dependent family. -/
theorem skew_budget_upper {δ σ c a D : ℝ} (hd : 0 < δ) (hd' : δ < 1/2) (hs : 0 < σ)
    (hc : 0 ≤ c) (ha : 0 < a) (hD : 1 ≤ D) (k : ℕ) (hk : k ≤ ⌈log 4/log (1+4*δ^2)⌉₊) :
    let r := max (‖(1:ℂ)-skewJ δ 1‖^2) (δ^2)
    let A := ((1+σ)/σ)^2
    let β := A*‖skew δ 1‖^2/r
    GeneralInexactness.Inner.workBudget c a D β r (δ^2) k * δ^2 ≤
      c + log (2*A)/a + (c+log D/a)*(log 4/4+log 4+1) + log 4/a := by
  intro r A β
  obtain ⟨he,hr,hb,hB⟩ := skew_initialization hd hd' hs
  change r/δ^2 ≤ 4 at hr
  change β = A*(1+4*δ^2) at hb
  change β ≤ 2*A at hB
  have h₁ : 1 ≤ (1+σ)/σ := (le_div_iff₀ hs).2 (by linarith)
  have hA : 1 ≤ A := by dsimp [A]; nlinarith [sq_nonneg ((1+σ)/σ-1)]
  have hβ : 1 ≤ β := hb ▸ one_le_mul_of_one_le_of_one_le hA (by nlinarith [sq_nonneg δ])
  have hδ : δ^2 ≤ 1 := by nlinarith [mul_pos (sub_pos.2 hd') (show 0 < 1/2+δ by linarith)]
  have hI : log (r/δ^2)/a ≤ log 4/a := div_le_div_of_nonneg_right
    (log_le_log (by rw [he]; positivity) hr) ha.le
  have hL : max (log β) 0/a ≤ log (2*A)/a := by
    rw [max_eq_left (log_nonneg hβ)]
    exact div_le_div_of_nonneg_right (log_le_log (by linarith) hB) ha.le
  let b := c+log D/a
  have hbn : 0 ≤ b := add_nonneg hc (div_nonneg (log_nonneg hD) ha.le)
  have h4 : 0 ≤ log 4 := log_nonneg (by norm_num)
  have hmain : (k:ℝ)*δ^2 ≤ log 4/4+log 4+1 := by
    have H := mul_le_mul_of_nonneg_right ((Nat.cast_le.mpr hk).trans (skew_work_bounds hd).2.le) (sq_nonneg δ)
    rw [add_mul,add_mul,show log 4/(4*δ^2)*δ^2=log 4/4 by field_simp] at H
    linarith [mul_le_mul_of_nonneg_left hδ h4]
  have hconst : 0 ≤ c+log (2*A)/a+log 4/a := by
    have := log_nonneg (by linarith : 1 ≤ 2*A); positivity
  unfold GeneralInexactness.Inner.workBudget GeneralInexactness.Inner.solveBudget
  nlinarith [mul_le_mul_of_nonneg_right (add_le_add hI hL) (sq_nonneg δ),
    mul_le_mul_of_nonneg_left hδ hconst, mul_le_mul_of_nonneg_left hmain hbn,
    show b = c+log D/a from rfl]


end
end InnerAnalysis.Tightness
