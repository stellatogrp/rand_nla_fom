import Applications.Proximal
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.Calculus.Gradient.Basic
import Mathlib.Analysis.Calculus.Deriv.AffineMap

/-! First-order characterizations of convexity and smoothness used by the
proximal subproblem, including the affine (L = 0) endpoint. -/
namespace Applications.Proximal
open scoped InnerProductSpace

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Quadratic lower and upper models for a μ-strongly convex, L-smooth objective. -/
def Models (f : H → ℝ) (G : H → H) (μ L : ℝ) : Prop :=
  ∀ x y, let err := f y - f x - ⟪G x,y-x⟫_ℝ
         μ/2*‖y-x‖^2 ≤ err ∧ err ≤ L/2*‖y-x‖^2

variable {f : H → ℝ} {G : H → H} {μ L : ℝ}

/-- Convexity and an L-Lipschitz gradient imply the quadratic models, by
restricting f to the segment from x to y and comparing its directional derivative. -/
theorem models_of_convex_lipschitz_gradient [CompleteSpace H] (hc : ConvexOn ℝ Set.univ f)
    (hg : ∀ x, HasGradientAt f (G x) x) (hl : ∀ x y, ‖G x-G y‖ ≤ L*‖x-y‖) :
    Models f G 0 L := by
  intro x y
  let d := y-x
  let l := AffineMap.lineMap (k := ℝ) x y
  have hd (t : ℝ) : HasDerivAt (f ∘ l) ⟪G (l t),d⟫_ℝ t :=
    (hg (l t)).hasFDerivAt.comp_hasDerivAt t AffineMap.hasDerivAt_lineMap
  have cv : ConvexOn ℝ Set.univ (f ∘ l) := by simpa using hc.comp_affineMap l
  have low := cv.le_slope_of_hasDerivAt (Set.mem_univ 0) (Set.mem_univ 1) zero_lt_one (hd 0)
  simp [l,slope] at low
  let F := fun t : ℝ => ⟪G x,d⟫_ℝ * t + (L/2*‖d‖^2)*t^2 - f (l t)
  have hF (t : ℝ) : HasDerivAt F (⟪G x,d⟫_ℝ + (L/2*‖d‖^2)*(2*t) - ⟪G (l t),d⟫_ℝ) t := by
    have hi := hasDerivAt_id t
    apply HasDerivAt.congr_deriv (((hi.const_mul _).add ((hi.pow 2).const_mul _)).sub (hd t))
    simp
  have hm : MonotoneOn F (Set.Icc 0 1) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc ..) (fun t _ => (hF t).continuousAt.continuousWithinAt)
      (fun t _ => (hF t).differentiableAt.differentiableWithinAt)
    intro t ht
    rw [interior_Icc] at ht
    rw [(hF t).deriv]
    have he : l t-x = t • d := by simp [l,d,AffineMap.lineMap_apply_module']
    have hi := mul_le_mul_of_nonneg_right (hl (l t) x) (norm_nonneg d)
    rw [he,norm_smul,Real.norm_eq_abs,abs_of_pos ht.1] at hi
    have hdot := real_inner_le_norm (G (l t)-G x) d
    rw [inner_sub_left] at hdot
    nlinarith
  have upper := hm (Set.left_mem_Icc.mpr zero_le_one) (Set.right_mem_Icc.mpr zero_le_one) zero_le_one
  simp [F,l] at upper
  change 0/2*‖d‖^2 ≤ f y-f x-⟪G x,d⟫_ℝ ∧ f y-f x-⟪G x,d⟫_ℝ ≤ L/2*‖d‖^2
  constructor <;> linarith

private theorem model_gap (hf : Models f G 0 L) (x y : H) (s : ℝ) (hs : 0 ≤ s) :
    (s-L/2*s^2)*‖G x-G y‖^2 ≤ f x-f y-⟪G y,x-y⟫_ℝ := by
  let d := G x-G y
  let v := x-s • d
  have hx := (hf x v).2
  have hy := (hf y v).1
  have h₁ : v-x = -(s • d) := by dsimp [v]; abel
  have h₂ : v-y = (x-y)-s • d := by dsimp [v]; abel
  simp only [h₁,inner_neg_right,real_inner_smul_right,norm_neg,norm_smul,Real.norm_eq_abs,
    abs_of_nonneg hs] at hx
  simp only [h₂,inner_sub_right,real_inner_smul_right,zero_div,zero_mul] at hy
  have he : ⟪G x,d⟫_ℝ-⟪G y,d⟫_ℝ = ‖d‖^2 := by rw [← inner_sub_left]; exact real_inner_self_eq_norm_sq d
  change _*‖d‖^2 ≤ _
  rw [inner_sub_right (G y) x y]
  nlinarith [congrArg (fun a => s*a) he]

/-- Baillon–Haddad and the Lipschitz gradient estimate follow from the two models. -/
theorem gradient_bounds (hf : Models f G 0 L) (hL : 0 ≤ L) (x y : H) :
    ‖G x-G y‖^2 ≤ L*⟪x-y,G x-G y⟫_ℝ ∧ ‖G x-G y‖ ≤ L*‖x-y‖ := by
  have hrev : ⟪G x,y-x⟫_ℝ = -⟪G x,x-y⟫_ℝ := by rw [← inner_neg_right,neg_sub]
  have hi : ⟪x-y,G x-G y⟫_ℝ = ⟪G x,x-y⟫_ℝ - ⟪G y,x-y⟫_ℝ := by rw [real_inner_comm,inner_sub_left]
  have hco : ‖G x-G y‖^2 ≤ L*⟪x-y,G x-G y⟫_ℝ := by
    rcases hL.eq_or_lt with h | h
    · subst L
      have H := model_gap hf x y 1 zero_le_one
      have hu := (hf y x).2
      simp only [zero_div, zero_mul,sub_zero,one_pow,one_mul] at H hu ⊢
      linarith
    · have H₁ := model_gap hf x y L⁻¹ (inv_nonneg.mpr h.le)
      have H₂ := model_gap hf y x L⁻¹ (inv_nonneg.mpr h.le)
      rw [norm_sub_rev,hrev] at H₂
      rw [hi]
      field_simp at H₁ H₂
      nlinarith
  refine ⟨hco,?_⟩
  by_contra! hh
  have hnorm : 0 < ‖G x-G y‖ := lt_of_le_of_lt (mul_nonneg hL (norm_nonneg _)) hh
  nlinarith [mul_le_mul_of_nonneg_left (real_inner_le_norm (x-y) (G x-G y)) hL,
    mul_pos (sub_pos.mpr hh) hnorm]

/-- Adding the proximal quadratic shifts both model curvatures by μ. -/
theorem proximal_models (hf : Models f G 0 L) (w : H) (μ : ℝ) :
    Models (fun x => f x + μ/2*‖x-w‖^2) (fun x => G x + μ • (x-w)) μ (L+μ) := by
  intro x y
  have he : y-w = (y-x)+(x-w) := by abel
  have h := hf x y
  dsimp only at h ⊢
  rw [he,norm_add_sq_real,inner_add_left,real_inner_smul_left,real_inner_comm (x-w) (y-x)]
  constructor <;> linarith

/-- Reset GD at L = 0 reaches the exact proximal solution in one iteration. -/
theorem gd_affine (hf : Models f G 0 0) {γ : ℝ} (hγ : 0 < γ) (x w : H) :
    let x' := x - γ • (G x + γ⁻¹ • (x-w))
    γ • G x' + x'-w = 0 := by
  intro x'
  have hg : G x' = G x := sub_eq_zero.mp (norm_le_zero_iff.mp (by
    simpa using (gradient_bounds hf le_rfl x' x).2))
  rw [hg]; dsimp [x']
  simp only [smul_add, smul_smul,mul_inv_cancel₀ hγ.ne',one_smul]; abel

theorem gd_from_models (hf : Models f G 0 L) (hL : 0 < L) {γ : ℝ} (hγ : 0 < γ)
    (x : ℕ → H) (w star : H) (hstar : γ • G star + star = w)
    (hstep : ∀ n, x (n+1) = x n - (2*γ/(γ*L+2)) • (G (x n)+γ⁻¹ • (x n-w))) (n : ℕ) :
    ‖γ • G (x n) + x n-w‖^2 ≤
      (1+γ*L)^2*((γ*L/(γ*L+2))^2)^n*‖γ • G (x 0)+x 0-w‖^2 := by
  subst w
  have eq (k : ℕ) : γ • G (x k) + x k - (γ • G star + star) =
      (x k-star)+γ • (G (x k)-G star) := by rw [smul_sub]; abel
  rw [eq,eq]
  apply gd_inner_solve (fun k => x k-star) (fun k => G (x k)-G star) hγ hL _ _ _ n
  · intro k; rw [hstep]
    match_scalars
    all_goals field_simp
    all_goals ring
  · exact fun k => (gradient_bounds hf hL.le _ _).1
  · exact fun k => (gradient_bounds hf hL.le _ _).2

private theorem smooth_decrease (hf : Models f G μ L) (hL : 0 < L) (x : H) :
    f (x-L⁻¹ • G x) ≤ f x - ‖G x‖^2/(2*L) := by
  have H := (hf x (x-L⁻¹ • G x)).2
  rw [show x-L⁻¹ • G x-x = -(L⁻¹ • G x) by abel] at H
  simp only [inner_neg_right,real_inner_smul_right,real_inner_self_eq_norm_sq,norm_neg,
    norm_smul,Real.norm_eq_abs,abs_of_pos (inv_pos.mpr hL)] at H
  field_simp at H ⊢
  nlinarith

theorem accelerated_from_models (hf : Models f G μ L) {q : ℝ} (hq : 0 < q) (hq' : q ≤ 1)
    (hμ : 0 < μ) (hL : 0 < L) (hstepSize : q^2/μ = L⁻¹) (hstar : G 0 = 0)
    (x prev : ℕ → H) (hreset : prev 0 = x 0) (hprev : ∀ k, prev (k+1) = x k)
    (hstep : ∀ k, let y := x k + ((1-q)/(1+q)) • (x k-prev k)
                  x (k+1) = y-L⁻¹ • G y) (n : ℕ) :
    ‖G (x n)‖^2 ≤ 2*(L/μ)*(1-q)^n*‖G (x 0)‖^2 := by
  let y k := x k + ((1-q)/(1+q)) • (x k-prev k)
  let z k := x k + ((1-q)/q) • (x k-prev k)
  have hgrowth v : μ/2*‖v‖^2 ≤ f v-f 0 := by simpa [hstar] using (hf 0 v).1
  apply accelerated_inner_solve hq hq' hμ hL.le (fun v => f v-f 0) G x y z
  · simp [z,hreset]
  · exact fun k => (acceleration_coordinates hq hμ (prev k) (x k) (G (y k))).1
  · intro k
    have H := (acceleration_coordinates hq hμ (prev k) (x k) (G (y k))).2
    change _ = (1-q) • z k + q • y k - (q/μ) • G (y k) at H
    rw [hstepSize] at H
    simpa only [z,hprev,hstep] using H
  · intro k
    have he : q^2/(2*μ) = 1/(2*L) := by rw [show q^2/(2*μ) = (q^2/μ)/2 by ring,hstepSize]; ring
    rw [hstep,he]; dsimp only [y]
    have Hd := smooth_decrease hf hL (x k + ((1-q)/(1+q)) • (x k-prev k))
    simp only [div_eq_mul_inv,one_mul] at Hd ⊢
    linarith only [Hd]
  · intro u v; linarith [(hf u v).1]
  · simp
  · intro k
    have H := smooth_decrease hf hL (x k)
    have H' := hgrowth (x k-L⁻¹ • G (x k))
    have : ‖G (x k)‖^2/(2*L) ≤ f (x k)-f 0 := by
      linarith [mul_nonneg (show 0 ≤ μ/2 by positivity) (sq_nonneg ‖x k-L⁻¹ • G (x k)‖)]
    linarith [(div_le_iff₀ (show 0 < 2*L by positivity)).mp this]
  · exact hgrowth _
  · have H := (hf (x 0) 0).1
    simp only [zero_sub,norm_neg,inner_neg_right] at H
    have hs := sq_nonneg ‖G (x 0)-μ • x 0‖
    rw [norm_sub_sq_real,real_inner_smul_right,norm_smul,Real.norm_eq_abs,abs_of_pos hμ] at hs
    apply (le_div_iff₀ (show 0 < 2*μ by positivity)).mpr
    nlinarith [mul_nonneg hμ.le (sub_nonneg.mpr H)]

/-- Graph-residual bound for accelerated GD on the actual proximal objective.
The iterates use the reset momentum recurrence from the manuscript. -/
theorem accelerated_ppm (hf : Models f G 0 L) (hL : 0 < L) {γ : ℝ} (hγ : 0 < γ)
    (x prev : ℕ → H) (w star : H) (hstar : γ • G star + star = w)
    (hreset : prev 0 = x 0) (hprev : ∀ k, prev (k+1) = x k)
    (hstep : ∀ k, let t := Real.sqrt (1+γ*L)
                  let y := x k + ((t-1)/(t+1)) • (x k-prev k)
                  x (k+1) = y-(L+1/γ)⁻¹ • (G y+γ⁻¹ • (y-w))) (n : ℕ) :
    ‖γ • G (x n)+x n-w‖^2 ≤
      2*(1+γ*L)*(1-1/Real.sqrt (1+γ*L))^n*‖γ • G (x 0)+x 0-w‖^2 := by
  let φ := fun v => f v + (1/γ)/2*‖v-w‖^2
  let P := fun v => G v + γ⁻¹ • (v-w)
  let q := 1/Real.sqrt (1+γ*L)
  obtain ⟨hq,hq',hs,hρ,hκ⟩ := accelerated_constants hγ hL
  have hm : Models (fun v => φ (v+star)) (fun v => P (v+star)) (1/γ) (L+1/γ) := by
    intro u v
    simpa [φ,P,one_div] using proximal_models hf w (1/γ) (u+star) (v+star)
  have h₀ : P (0+star) = 0 := by
    dsimp [P]; rw [zero_add,← hstar]
    rw [show star-(γ • G star+star) = -(γ • G star) by abel,smul_neg,smul_smul,inv_mul_cancel₀ hγ.ne',one_smul,add_neg_cancel]
  have hc (k : ℕ) : x (k+1)-star =
      (x k-star+((1-q)/(1+q)) • ((x k-star)-(prev k-star))) -
        (L+1/γ)⁻¹ • P ((x k-star+((1-q)/(1+q)) • ((x k-star)-(prev k-star)))+star) := by
    dsimp only [q]
    rw [hρ, hstep]
    simp only [P,sub_sub_sub_cancel_right,sub_add_eq_add_sub]
    abel_nf
  have H := accelerated_from_models hm hq hq'.le (one_div_pos.mpr hγ)
    (show 0 < L+1/γ by positivity) (by simpa only [one_div] using hs) h₀
    (fun k => x k-star) (fun k => prev k-star) (by rw [hreset]) (fun k => by rw [hprev]) hc n
  simp only [sub_add_cancel,hκ] at H
  have hr k : γ • G (x k)+x k-w = γ • P (x k) := by
    dsimp [P]; rw [smul_add,smul_smul,mul_inv_cancel₀ hγ.ne',one_smul]; abel
  rw [hr n,hr 0,norm_smul,norm_smul,mul_pow,mul_pow]
  nlinarith [mul_le_mul_of_nonneg_left H (sq_nonneg ‖γ‖)]

end Applications.Proximal
