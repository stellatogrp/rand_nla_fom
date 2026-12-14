import InnerAnalysis.Accounting
import Mathlib.Analysis.Asymptotics.Defs

/-! Accuracy dependence at fixed initialization, including R(w₀) = 0. -/
namespace GeneralInexactness.Inner
open Filter Real Set Asymptotics
open scoped Topology

private theorem combined_logs {a i f : ℝ} (ha : 0 ≤ a) (hi : 0 < i) (hf : 0 < f) :
    max (log (a/i)) 0 + log (i/f) = log (max a i / f) := by
  rcases le_or_gt a i with h | h
  · simp [max_eq_right h, max_eq_right (log_nonpos (div_nonneg ha hi.le) ((div_le_one hi).mpr h))]
  · have hp := hi.trans h
    rw [max_eq_left h.le, max_eq_left (log_nonneg ((one_le_div hi).mpr h.le)),
      log_div hp.ne' hi.ne', log_div hi.ne' hf.ne', log_div hp.ne' hf.ne']
    ring

/-- a is the fixed cold-error numerator, R is the squared initial residual, and
g = γ². The initialization terms together cost at most a constant plus 2 log(1/δ)/rate. -/
theorem fixed_initial_budget {a R g δ : ℝ} (ha : 0 ≤ a) (hg : 0 < g)
    (hδ : 0 < δ) (hδ' : δ ≤ 1) (c rate D k : ℝ) (hr : 0 < rate) :
    let f := g*δ^2
    let i := max R f
    workBudget c rate D (a/i) i f k ≤
      c + k*(c+log D/rate) + (log (max a (max R g)/g) + 2*log (1/δ))/rate := by
  dsimp only
  let f := g*δ^2
  let i := max R f
  have hf : 0 < f := by dsimp [f]; positivity
  have hi : 0 < i := hf.trans_le (le_max_right ..)
  have hfg : f ≤ g := by dsimp [f]; nlinarith [mul_nonneg hg.le (mul_nonneg hδ.le (sub_nonneg.mpr hδ'))]
  have hmax : max a i ≤ max a (max R g) := max_le_max_left _ (max_le_max_left _ hfg)
  have hm : 0 < max a (max R g) := hg.trans_le ((le_max_right ..).trans (le_max_right ..))
  have h := log_le_log (div_pos (hi.trans_le (le_max_right ..)) hf)
    (div_le_div_of_nonneg_right hmax hf.le)
  rw [← combined_logs ha hi hf] at h
  have he : log (max a (max R g)/f) = log (max a (max R g)/g) + 2*log (1/δ) := by
    unfold f
    rw [log_div hm.ne' hf.ne', log_div hm.ne' hg.ne', log_mul hg.ne' (sq_pos_of_pos hδ).ne',
      log_pow, log_div one_ne_zero hδ.ne',log_one]; ring
  rw [he] at h
  change c + max (log (a/i)) 0/rate + k*(c+log D/rate) + log (i/f)/rate ≤ _
  have H := div_le_div_of_nonneg_right h hr.le
  rw [add_div] at H
  linarith only [H]

/-- W can be expected or deterministic total work. Only the fixed-state budget
and the pathwise (or expected) quadratic outer iteration bound are used. -/
theorem total_work_isBigO {a R g c rate D K : ℝ} {W k : ℝ → ℝ}
    (ha : 0 ≤ a) (hg : 0 < g) (hc : 0 ≤ c) (hr : 0 < rate) (hD : 1 ≤ D)
    (houter : ∀ δ > 0, k δ ≤ K/δ^2) (hW : ∀ δ > 0, 0 ≤ W δ)
    (hbudget : ∀ δ > 0, W δ ≤ workBudget c rate D (a/max R (g*δ^2))
      (max R (g*δ^2)) (g*δ^2) (k δ)) :
    W =O[𝓝[>] 0] (fun δ : ℝ => 1/δ^2) := by
  let b := log (max a (max R g)/g)
  have hb : 0 ≤ b := log_nonneg ((one_le_div hg).mpr ((le_max_right ..).trans (le_max_right ..)))
  refine isBigO_iff.mpr ⟨c + K*(c+log D/rate) + (b+2)/rate, ?_⟩
  filter_upwards [Ioo_mem_nhdsGT (zero_lt_one : (0:ℝ) < 1)] with δ hδ
  have hp := hδ.1
  rw [Real.norm_eq_abs,abs_of_nonneg (hW δ hp),Real.norm_eq_abs,abs_of_pos (by positivity)]
  have h := (hbudget δ hp).trans (fixed_initial_budget ha hg hp hδ.2.le c rate D (k δ) hr)
  let t := 1/δ^2
  have ht : 1 ≤ t := (one_le_div (sq_pos_of_pos hp)).mpr (by nlinarith [hδ.2, mul_pos hp (sub_pos.mpr hδ.2)])
  have hl : log (1/δ) ≤ t := (log_le_self (by positivity)).trans (by
    dsimp [t]; exact one_div_le_one_div_of_le (sq_pos_of_pos hp) (by nlinarith [mul_pos hp (sub_pos.mpr hδ.2)]))
  have hk : k δ ≤ K*t := by simpa [t,div_eq_mul_inv] using houter δ hp
  have hcoef : 0 ≤ c+log D/rate := add_nonneg hc (div_nonneg (log_nonneg hD) hr.le)
  have hc' := mul_le_mul_of_nonneg_left ht hc
  have hb' := mul_le_mul_of_nonneg_left ht hb
  have hl' : (b+2*log (1/δ))/rate ≤ (b+2)*t/rate := by
    apply div_le_div_of_nonneg_right _ hr.le; nlinarith
  change W δ ≤ (c+K*(c+log D/rate)+(b+2)/rate)*t
  change W δ ≤ c+k δ*(c+log D/rate)+(b+2*log (1/δ))/rate at h
  calc
    _ ≤ _ := h
    _ ≤ c*t+(K*t)*(c+log D/rate)+(b+2)*t/rate :=
      add_le_add (add_le_add (by simpa using hc') (mul_le_mul_of_nonneg_right hk hcoef)) hl'
    _ = _ := by ring

/-- The same budget transfers a logarithmic outer rate to total work. -/
theorem total_work_log {a R g c rate D : ℝ} {W k : ℝ → ℝ}
    (ha : 0 ≤ a) (hg : 0 < g) (hc : 0 ≤ c) (hr : 0 < rate) (hD : 1 ≤ D)
    (hk : k =O[𝓝[>] 0] (fun δ : ℝ => log (1/δ))) (hW : ∀ δ > 0, 0 ≤ W δ)
    (hbudget : ∀ δ > 0, W δ ≤ workBudget c rate D (a/max R (g*δ^2))
      (max R (g*δ^2)) (g*δ^2) (k δ)) :
    W =O[𝓝[>] 0] (fun δ : ℝ => log (1/δ)) := by
  obtain ⟨K,hK⟩ := isBigO_iff.mp hk
  let b := log (max a (max R g)/g)
  have hb : 0 ≤ b := log_nonneg ((one_le_div hg).mpr ((le_max_right ..).trans (le_max_right ..)))
  refine isBigO_iff.mpr ⟨c+K*(c+log D/rate)+(b+2)/rate, ?_⟩
  filter_upwards [Ioo_mem_nhdsGT (exp_pos (-1)),hK] with δ hδ hcount
  have hp := hδ.1
  have hl : 1 ≤ log (1/δ) := by
    have H := log_lt_log hp hδ.2
    rw [log_exp] at H; rw [log_div one_ne_zero hp.ne', log_one]; linarith
  simp only [Real.norm_eq_abs, abs_of_nonneg (show 0 ≤ log (1/δ) by linarith)] at hcount ⊢
  rw [abs_of_nonneg (hW δ hp)]
  have hδ' : δ ≤ 1 := hδ.2.le.trans (exp_le_one_iff.mpr (by norm_num))
  have h := (hbudget δ hp).trans (fixed_initial_budget ha hg hp hδ' c rate D (k δ) hr)
  change W δ ≤ c+k δ*(c+log D/rate)+(b+2*log (1/δ))/rate at h
  have hcoef : 0 ≤ c+log D/rate := add_nonneg hc (div_nonneg (log_nonneg hD) hr.le)
  calc
    _ ≤ _ := h
    _ ≤ c*log (1/δ)+(K*log (1/δ))*(c+log D/rate)+(b+2)*log (1/δ)/rate := by
      apply add_le_add (add_le_add (by simpa using mul_le_mul_of_nonneg_left hl hc)
        (mul_le_mul_of_nonneg_right ((le_abs_self _).trans hcount) hcoef))
      apply div_le_div_of_nonneg_right _ hr.le
      nlinarith [mul_le_mul_of_nonneg_left hl hb]
    _ = _ := by ring

end GeneralInexactness.Inner
