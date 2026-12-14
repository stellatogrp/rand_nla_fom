import Paper.ApplicationPrimitives
import Applications.Acceleration
import InnerAnalysis.WarmStart
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-! Smooth proximal subproblems. The GD iterate-distance and accelerated
objective estimates are the two cited Nesterov estimates. -/

namespace Applications.Proximal

theorem gd_constants {γ L : ℝ} (hγ : 0 < γ) (hL : 0 ≤ L) :
    2 / ((L + 1/γ) + 1/γ) = 2*γ / (γ*L+2) ∧
    ((L + 1/γ - 1/γ) / ((L + 1/γ) + 1/γ))^2 = (γ*L/(γ*L+2))^2 ∧
    (L + 1/γ) / (1/γ) = 1+γ*L := by
  have h₁ : γ * L + 2 ≠ 0 := by positivity
  have h₂ : L + 1/γ + 1/γ ≠ 0 := by positivity
  constructor <;> [skip; constructor] <;> field_simp <;> ring

open scoped InnerProductSpace

/-- One GD update on the proximal objective, using cocoercivity of ∇f.
d and g are the differences from the exact proximal point and its gradient. -/
theorem gd_step {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (d g : H) {γ L : ℝ} (hγ : 0 < γ) (hL : 0 ≤ L)
    (hco : ‖g‖^2 ≤ L * ⟪d,g⟫_ℝ) :
    ‖d - (2*γ/(γ*L+2)) • (g + γ⁻¹ • d)‖^2 ≤ (γ*L/(γ*L+2))^2*‖d‖^2 := by
  have hp : 0 < γ*L+2 := by positivity
  have he : d - (2*γ/(γ*L+2)) • (g + γ⁻¹ • d) =
      (γ/(γ*L+2)) • (L • d - (2:ℝ) • g) := by
    match_scalars
    all_goals field_simp
    all_goals ring
  rw [he, norm_smul, mul_pow, norm_sub_sq_real, real_inner_smul_left, real_inner_smul_right]
  simp only [norm_smul, Real.norm_eq_abs, abs_of_nonneg hL, abs_of_pos (by norm_num : (0:ℝ)<2),
    abs_of_pos (div_pos hγ hp), mul_pow]
  field_simp
  nlinarith [mul_nonneg (sq_nonneg γ) (sub_nonneg.mpr hco)]

/-- The deterministic GD residual envelope for all inner iterates.
d is distance in vector coordinates from the proximal minimizer, and
g is the gradient difference, so the graph residual is d + γg. -/
theorem gd_inner_solve {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (d g : ℕ → H) {γ L : ℝ} (hγ : 0 < γ) (hL : 0 < L)
    (hstep : ∀ n, d (n+1) = d n - (2*γ/(γ*L+2)) • (g n + γ⁻¹ • d n))
    (hco : ∀ n, ‖g n‖^2 ≤ L * ⟪d n,g n⟫_ℝ) (hlip : ∀ n, ‖g n‖ ≤ L*‖d n‖) (n : ℕ) :
    ‖d n + γ • g n‖^2 ≤ (1+γ*L)^2 * ((γ*L/(γ*L+2))^2)^n * ‖d 0 + γ • g 0‖^2 := by
  let α := (γ*L/(γ*L+2))^2
  have ha : 0 ≤ α := sq_nonneg _
  have hd (k : ℕ) : ‖d k‖^2 ≤ α^k*‖d 0‖^2 := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [hstep, pow_succ' α k, mul_assoc]
      exact (gd_step _ _ hγ hL.le (hco k)).trans (mul_le_mul_of_nonneg_left ih ha)
  have H₀ : ‖d 0‖^2 ≤ ‖d 0 + γ • g 0‖^2 := by
    have hinner : 0 ≤ ⟪d 0,g 0⟫_ℝ := nonneg_of_mul_nonneg_right ((sq_nonneg _).trans (hco 0)) hL
    rw [norm_add_sq_real, real_inner_smul_right]
    nlinarith [mul_nonneg hγ.le hinner, sq_nonneg ‖γ • g 0‖]
  have Hn : ‖d n + γ • g n‖ ≤ (1+γ*L)*‖d n‖ := by
    have h := norm_add_le (d n) (γ • g n)
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hγ] at h
    nlinarith [mul_le_mul_of_nonneg_left (hlip n) hγ.le]
  calc
    _ ≤ ((1+γ*L)*‖d n‖)^2 := pow_le_pow_left₀ (norm_nonneg _) Hn 2
    _ ≤ (1+γ*L)^2 * (α^n * ‖d 0+γ • g 0‖^2) := by rw [mul_pow]; gcongr; exact (hd n).trans (by gcongr)
    _ = _ := by ring

/-- The objective estimate and the smooth/strongly convex inequalities in the appendix. -/
theorem accelerated_residual {μ L α gap gap₀ d₀ g g₀ : ℝ} (n : ℕ)
    (hL : 0 ≤ L) (hα : 0 ≤ α) (hgrad : g ≤ 2*L*gap)
    (hAGD : gap ≤ α^n*(gap₀+μ/2*d₀)) (hlower : μ/2*d₀ ≤ gap₀)
    (hupper : gap₀ ≤ g₀/(2*μ)) :
    g ≤ 2*(L/μ)*α^n*g₀ := by
  have h : gap₀ + μ/2*d₀ ≤ g₀/μ := by
    have e : g₀/(2*μ) = (g₀/μ)/2 := by ring
    rw [e] at hupper
    linarith
  calc
    g ≤ 2*L*(α^n*(gap₀+μ/2*d₀)) := hgrad.trans (by gcongr)
    _ ≤ 2*L*(α^n*(g₀/μ)) := by gcongr
    _ = _ := by ring

/-- Residual contraction along the accelerated trajectory. f is the proximal
objective gap, translated so that its minimizer is the origin. The last three
hypotheses are the gradient and quadratic growth bounds of smooth strong convexity. -/
theorem accelerated_inner_solve {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    {q μ L : ℝ} (hq : 0 < q) (hq' : q ≤ 1) (hμ : 0 < μ) (hL : 0 ≤ L)
    (f : H → ℝ) (grad : H → H) (x y z : ℕ → H) (hreset : z 0 = x 0)
    (hy : ∀ n, x n-y n = q • (y n-z n))
    (hz : ∀ n, z (n+1) = (1-q) • z n + q • y n - (q/μ) • grad (y n))
    (hdesc : ∀ n, f (x (n+1)) ≤ f (y n) - q^2/(2*μ)*‖grad (y n)‖^2)
    (hconv : ∀ v w, f v + ⟪grad v,w-v⟫_ℝ + μ/2*‖w-v‖^2 ≤ f w)
    (hopt : f 0 = 0) (hgrad : ∀ n, ‖grad (x n)‖^2 ≤ 2*L*f (x n))
    (hgrowth : μ/2*‖x 0‖^2 ≤ f (x 0)) (hinit : f (x 0) ≤ ‖grad (x 0)‖^2/(2*μ)) (n : ℕ) :
    ‖grad (x n)‖^2 ≤ 2*(L/μ)*(1-q)^n*‖grad (x 0)‖^2 := by
  have hE := accelerated_objective (sub_nonneg.mpr hq') hμ.le (fun n => f (x n)) z
    (fun i => by
      rw [hz]
      apply accelerated_step hμ hq hq' _ _ _ (hdesc i)
      · rw [← hy]
        linarith [hconv (y i) (x i), mul_nonneg (by positivity : 0 ≤ μ/2) (sq_nonneg ‖x i-y i‖)]
      · simpa [hopt, sub_eq_add_neg] using hconv (y i) 0) n
  rw [hreset] at hE
  exact accelerated_residual n hL (sub_nonneg.mpr hq') (hgrad n) hE hgrowth hinit

theorem accelerated_constants {γ L : ℝ} (hγ : 0 < γ) (hL : 0 < L) :
    let κ := 1+γ*L
    let q := 1/Real.sqrt κ
    0 < q ∧ q < 1 ∧ q^2/(1/γ) = 1/(L+1/γ) ∧
      (1-q)/(1+q) = (Real.sqrt κ-1)/(Real.sqrt κ+1) ∧ 2*((L+1/γ)/(1/γ)) = 2*κ := by
  dsimp only
  have hκ : 1 < 1+γ*L := by nlinarith [mul_pos hγ hL]
  have hr : 1 < Real.sqrt (1+γ*L) := by
    nlinarith [Real.sq_sqrt (show 0 ≤ 1+γ*L by linarith), Real.sqrt_nonneg (1+γ*L)]
  refine ⟨by positivity, (div_lt_one (by linarith)).mpr hr, ?_, ?_, ?_⟩
  · rw [div_pow, Real.sq_sqrt (by linarith)]
    field_simp
    ring
  · field_simp
  · field_simp; ring

noncomputable section
open Real Set

/-- b = χ + log D̃ on (0,1), with k = χ + log C₀. -/
def b (k x : ℝ) := k + 2 * log (1+x) + 2 * log (1+2*x) - 2 * log x
def ψ (x : ℝ) := 2*(1-x^2)/(1+2*x)
def h (k x : ℝ) := 1/x - 1 - ψ x - b k x
def cost (k x : ℝ) := (1+x)/(1-x) * b k x

private theorem db (k : ℝ) {x : ℝ} (hx : 0 < x) :
    HasDerivAt (b k) (2/(1+x)+4/(1+2*x)-2/x) x := by
  have i := hasDerivAt_id x
  apply HasDerivAt.congr_deriv ((((((i.const_add 1).log (by positivity)).const_mul 2).const_add k).add
    ((((i.const_mul 2).const_add 1).log (by positivity)).const_mul 2)).sub
    ((i.log hx.ne').const_mul 2))
  simp [div_eq_mul_inv]; ring

private theorem dψ {x : ℝ} (hx : 0 < x) :
    HasDerivAt ψ (-(4*(x^2+x+1))/(1+2*x)^2) x := by
  have i := hasDerivAt_id x
  apply HasDerivAt.congr_deriv (((((i.pow 2).const_sub 1).const_mul 2).div ((i.const_mul 2).const_add 1)
    (by positivity)))
  simp; ring

private theorem dh (k : ℝ) {x : ℝ} (hx : 0 < x) :
    HasDerivAt (h k) (-((1-x)^2/x^2) - (1-x)/(1+x) - 4*x*(1-x)/(1+2*x)^2) x := by
  have i := hasDerivAt_id x
  apply HasDerivAt.congr_deriv ((((((hasDerivAt_const x (1:ℝ)).div i hx.ne').sub_const 1).sub (dψ hx)).sub
    (db k hx)))
  simp
  field_simp
  ring

private theorem dcost (k : ℝ) {x : ℝ} (hx : 0 < x) (hx' : x < 1) :
    HasDerivAt (cost k) (-2/(1-x)^2 * h k x) x := by
  have i := hasDerivAt_id x
  have hn : 1-x ≠ 0 := by linarith
  apply HasDerivAt.congr_deriv ((((i.const_add 1).div (i.const_sub 1) hn).mul (db k hx)))
  simp [h, ψ]
  field_simp
  ring

private theorem h_decreasing (k : ℝ) : StrictAntiOn (h k) (Ioo 0 1) := by
  apply strictAntiOn_of_deriv_neg (convex_Ioo ..)
  · exact fun x hx => (dh k hx.1).continuousAt.continuousWithinAt
  · intro x hx
    rw [interior_Ioo] at hx
    rw [(dh k hx.1).deriv]
    have : 0 < 1-x := sub_pos.mpr hx.2
    have hx' := hx.1
    have : 0 < (1-x)/(1+x) := by positivity
    have : 0 ≤ 4*x*(1-x)/(1+2*x)^2 := by positivity
    have : 0 ≤ (1-x)^2/x^2 := by positivity
    linarith

private theorem root_exists {k : ℝ} (hk : 0 ≤ k) : ∃ x ∈ Ioo 0 (1/2 : ℝ), h k x = 0 := by
  let f := fun x : ℝ => 1 - x*(1 + ψ x + k + 2*log (1+x) + 2*log (1+2*x)) + 2*(x*log x)
  have hf : ContinuousOn f (Icc 0 (1/2:ℝ)) := by
    intro x hx
    have hx' := hx.1
    have hl := continuous_mul_log.continuousAt (x := x)
    apply ContinuousAt.continuousWithinAt
    dsimp [f, ψ]
    fun_prop (disch := positivity)
  have he {x : ℝ} (hx : x ≠ 0) : f x = x*h k x := by
    dsimp [f, h, b]; field_simp; ring
  have hl : 1/2 ≤ log 2 := by
    have := one_sub_inv_le_log_of_pos (by norm_num : 0 < (2:ℝ))
    linarith
  have hhalf : f (1/2) < 0 := by
    rw [he (by norm_num)]
    have hl₁ := log_nonneg (show (1:ℝ) ≤ 1+1/2 by norm_num)
    have hl₂ := log_nonpos (show (0:ℝ) ≤ 1/2 by norm_num) (by norm_num : (1:ℝ)/2 ≤ 1)
    norm_num [h, ψ, b] at *; linarith
  have hzero : 0 < f 0 := by norm_num [f]
  obtain ⟨x, hx, hx'⟩ := intermediate_value_Icc' (by norm_num : (0:ℝ) ≤ 1/2) hf
    (show (0:ℝ) ∈ Icc (f (1/2)) (f 0) from ⟨hhalf.le, hzero.le⟩)
  have hx_pos : 0 < x := lt_of_le_of_ne hx.1 (by rintro rfl; linarith)
  have hx_lt : x < 1/2 := lt_of_le_of_ne hx.2 (by rintro rfl; linarith)
  exact ⟨x, ⟨hx_pos,hx_lt⟩, (mul_eq_zero.mp ((he hx_pos.ne').symm.trans hx')).resolve_left hx_pos.ne'⟩

/-- Unique global optimizer for both PPM inner solvers. The warm-start lemma gives
g ≥ cost, with equality through σ₁ = (√13−1)/4 > 1/2. -/
theorem optimal_sigma {k : ℝ} (hk : 0 ≤ k) (g : ℝ → ℝ)
    (hlower : ∀ x ∈ Ioo 0 1, cost k x ≤ g x)
    (hexact : ∀ x ∈ Ioo 0 (1/2), cost k x = g x) :
    ∃ x ∈ Ioo 0 (1/2), h k x = 0 ∧ x < 1/(3/2+k) ∧
      (∀ y ∈ Ioo 0 1, h k y = 0 → y = x) ∧
      ∀ y ∈ Ioo 0 1, y ≠ x → g x < g y := by
  obtain ⟨x, hx, hz⟩ := root_exists hk
  have hx' : x ∈ Ioo (0:ℝ) 1 := ⟨hx.1, by linarith [hx.2]⟩
  have anti := h_decreasing k
  have hψ : 1/2 < ψ x := by
    unfold ψ; apply (lt_div_iff₀ (by linarith [hx.1])).mpr
    nlinarith [mul_pos hx.1 (sub_pos.mpr hx.2), hx.2]
  have hb : k ≤ b k x := by
    dsimp [b]; linarith [log_nonneg (by linarith [hx.1] : 1 ≤ 1+x),
      log_nonneg (by linarith [hx.1] : 1 ≤ 1+2*x), log_nonpos hx.1.le hx'.2.le]
  refine ⟨x, hx, hz, ?_, fun y hy hyz => anti.injOn hy hx' (hyz.trans hz.symm), ?_⟩
  · apply (lt_div_iff₀ (by linarith : (0:ℝ) < 3/2+k)).mpr
    have hi : 3/2+k < 1/x := by unfold h at hz; linarith
    linarith [(lt_div_iff₀ hx.1).mp hi]
  · intro y hy hyx
    rw [← hexact x hx]
    apply lt_of_lt_of_le _ (hlower y hy)
    rcases lt_or_gt_of_ne hyx with hyx | hxy
    · apply strictAntiOn_of_deriv_neg (convex_Icc y x) _ _ (left_mem_Icc.mpr hyx.le)
        (right_mem_Icc.mpr hyx.le) hyx
      · exact fun z hz' => (dcost k (hy.1.trans_le hz'.1) (hz'.2.trans_lt hx'.2)).continuousAt.continuousWithinAt
      · intro z hz'; rw [interior_Icc] at hz'
        have hi : z ∈ Ioo (0:ℝ) 1 := ⟨hy.1.trans hz'.1, hz'.2.trans hx'.2⟩
        rw [(dcost k hi.1 hi.2).deriv]
        exact mul_neg_of_neg_of_pos (div_neg_of_neg_of_pos (by norm_num) (sq_pos_of_pos (sub_pos.mpr hi.2)))
          (hz ▸ anti hi hx' hz'.2)
    · apply strictMonoOn_of_deriv_pos (convex_Icc x y) _ _ (left_mem_Icc.mpr hxy.le)
        (right_mem_Icc.mpr hxy.le) hxy
      · exact fun z hz' => (dcost k (hx'.1.trans_le hz'.1) (hz'.2.trans_lt hy.2)).continuousAt.continuousWithinAt
      · intro z hz'; rw [interior_Icc] at hz'
        have hi : z ∈ Ioo (0:ℝ) 1 := ⟨hx'.1.trans hz'.1, hz'.2.trans hy.2⟩
        rw [(dcost k hi.1 hi.2).deriv]
        exact mul_pos_of_neg_of_neg (div_neg_of_neg_of_pos (by norm_num) (sq_pos_of_pos (sub_pos.mpr hi.2)))
          (hz ▸ anti hx' hi hz'.1)

open GeneralInexactness.Inner

theorem leadingCost_optimum {χ C : ℝ} (hχ : 0 ≤ χ) (hC : 1 ≤ C) :
    ∃ x ∈ Ioo 0 (1/2), h (χ + log C) x = 0 ∧ x < 1/(3/2+χ+log C) ∧
      (∀ y ∈ Ioo 0 1, h (χ + log C) y = 0 → y = x) ∧
      ∀ y ∈ Ioo 0 1, y ≠ x → leadingCost χ C x < leadingCost χ C y := by
  have hCp : 0 < C := by linarith
  have eqCost {x : ℝ} (hx : 0 < x) :
      b (χ + log C) x = χ + log ((1+x)^2*C*(1+2*x)^2/x^2) := by
    rw [log_div (by positivity) (by positivity), log_mul (by positivity) (by positivity),
      log_mul (by positivity) hCp.ne']
    simp only [b, log_pow]; ring
  rw [add_assoc (3/2 : ℝ)]
  apply optimal_sigma (add_nonneg hχ (log_nonneg hC))
  · intro x hx
    have hs := warm_start (1:ℝ) 0 x hx.1 hx.2 (by simp)
      (by simp [Real.norm_eq_abs, abs_of_pos hx.1])
    have hl : (1+2*x)^2 ≤ warmFactorSq x := by
      simpa [Real.norm_eq_abs, abs_of_pos (by linarith [hx.1] : 0 < 1+x+x), two_mul, add_assoc] using hs
    unfold cost leadingCost; rw [eqCost hx.1]
    have hx₁ := hx.1
    have hx₂ := sub_pos.mpr hx.2
    gcongr
  · intro x hx
    have hsmall : 2*x ≤ 3-4*x^2 := by nlinarith [mul_pos hx.1 (sub_pos.mpr hx.2), hx.2]
    simp only [cost, leadingCost, eqCost hx.1, warmFactorSq, if_pos hsmall]

end
end Applications.Proximal
