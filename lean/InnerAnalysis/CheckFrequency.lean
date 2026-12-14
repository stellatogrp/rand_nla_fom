import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic

/-! Stride selection (lem:check-frequency-s-star). Costs are positive where divided by. -/
namespace InnerAnalysis

theorem stride_allowance {α : ℝ} (hα : 0 < α) (hα' : α < 1) {s : ℕ} (hs : 0 < s) :
    (s : ℝ) / (1 - α ^ s) ≤ s + 1 / Real.log (1 / α) := by
  let a := Real.log (1 / α)
  have ha : 0 < a := Real.log_pos (by simpa [one_div] using (one_lt_inv₀ hα).2 hα')
  have hd : 0 < 1 - α ^ s := sub_pos.mpr (pow_lt_one₀ hα.le hα' hs.ne')
  have hp : 0 < α ^ s := pow_pos hα _
  have h := Real.add_one_le_exp ((s : ℝ) * a)
  rw [Real.exp_nat_mul, Real.exp_log (by positivity : 0 < 1 / α), div_pow, one_pow] at h
  replace h := (le_div_iff₀ hp).mp h
  change _ ≤ s + 1 / a
  apply (div_le_iff₀ hd).mpr
  apply (le_of_mul_le_mul_right _ ha)
  field_simp
  nlinarith

/-- Replacing the geometric allowance in the cost bound loses at most half a stride. -/
theorem stride_overhead {α : ℝ} (hα : 0 < α) (hα' : α < 1) {s : ℕ} (hs : 0 < s) :
    s + 1/Real.log (1/α) - (s:ℝ)/(1-α^s) ≤ s/2 := by
  let f x := Real.log x + 2*(1-x)/(1+x)
  have hd x (hx : 0 < x) : HasDerivAt f ((1-x)^2/(x*(1+x)^2)) x := by
    have hi := hasDerivAt_id x
    convert! (Real.hasDerivAt_log hx.ne').add (((hi.const_sub 1).const_mul 2).div
      (hi.const_add 1) (by positivity)) using 1
    all_goals first | rfl | (simp [id]; field_simp; ring)
  have mono : MonotoneOn f (Set.Ioi 0) := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ioi _)
    (fun x hx ↦ (hd x hx).continuousAt.continuousWithinAt)
    (fun x hx ↦ (hd x (interior_subset hx)).hasDerivWithinAt)
    (fun x hx ↦ div_nonneg (sq_nonneg _) (mul_nonneg (interior_subset hx).le (sq_nonneg _)))
  have hq := pow_lt_one₀ hα.le hα' hs.ne'
  have H := mono (pow_pos hα s) (by norm_num : (1:ℝ) ∈ Set.Ioi 0) hq.le
  simp [f] at H
  have ha := Real.log_pos ((one_lt_div hα).2 hα')
  have hl : Real.log (1/α) = -Real.log α := by simp
  have h := (div_le_iff₀ (show 0 < 1+α^s by positivity)).1
    (show 2*(1-α^s)/(1+α^s) ≤ -s*Real.log α by linarith)
  apply le_of_mul_le_mul_right (a := Real.log (1/α)) _ ha
  apply le_of_mul_le_mul_right (a := 1-α^s) _ (sub_pos.mpr hq)
  field_simp
  nlinarith [h]

theorem check_cost_bound {init outer inner test K Kmax N Nmax s : ℝ}
    (hK : K ≤ Kmax) (hN : N ≤ Nmax) (ho : 0 ≤ outer) (hi : 0 ≤ inner) (ht : 0 ≤ test)
    (hs : 0 < s) :
    init + outer * (K + 1) + inner * N + test * (K + 1 + N/s) ≤
    init + outer * (Kmax + 1) + inner * Nmax + test * (Kmax + 1 + Nmax/s) := by gcongr

/-- The stride-dependent cost is a constant plus a·s + b/s. -/
theorem stride_cost {init outer inner test K T s : ℝ} (hs : s ≠ 0) :
    init + outer*K + inner*(K*s+T) + test*(K+(K*s+T)/s) =
      (init + outer*K + inner*T + 2*test*K) + inner*K*s + test*T/s := by
  field_simp; ring

private theorem stride_cost_mono {a b x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    a*x + b/x ≤ a*y + b/y ↔ 0 ≤ (y-x) * (a*x*y-b) := by
  field_simp
  constructor <;> intro h <;> linarith only [h]

/-- At least one of the two adjacent positive integers attains the global minimum.
Clipping the floor at one also covers continuous optima below one. -/
theorem optimal_integer_stride {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    let r := Real.sqrt (b/a)
    ∃ n ∈ ({max 1 ⌊r⌋₊, ⌈r⌉₊} : Finset ℕ), 0 < n ∧
      ∀ m : ℕ, 0 < m → a*n + b/n ≤ a*m + b/m := by
  intro r
  have hr : 0 < r := Real.sqrt_pos.2 (div_pos hb ha)
  have he : a*r^2 = b := by
    rw [show r^2 = b/a from Real.sq_sqrt (div_nonneg hb.le ha.le)]
    field_simp
  let f := max 1 ⌊r⌋₊
  let c := ⌈r⌉₊
  have hf : 0 < f := lt_of_lt_of_le Nat.zero_lt_one (le_max_left ..)
  have hc : 0 < c := Nat.ceil_pos.mpr hr
  let cost := fun n : ℕ => a*n + b/n
  have hnear (m : ℕ) (hm : 0 < m) : cost f ≤ cost m ∨ cost c ≤ cost m := by
    by_cases hm' : (m : ℝ) ≤ r
    · left
      have hf' : f = ⌊r⌋₊ := max_eq_right ((show 1 ≤ m from hm).trans (Nat.le_floor hm'))
      have hmf : m ≤ f := hf' ▸ Nat.le_floor hm'
      have hfr : (f : ℝ) ≤ r := hf' ▸ Nat.floor_le hr.le
      apply (stride_cost_mono (by exact_mod_cast hf) (by exact_mod_cast hm)).2
      refine mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr (by exact_mod_cast hmf)) (sub_nonpos.mpr ?_)
      rw [← he, sq]; exact (mul_assoc ..).le.trans (mul_le_mul_of_nonneg_left
        (mul_le_mul hfr hm' (by positivity) hr.le) ha.le)
    · right
      have hrc : r ≤ (c : ℝ) := Nat.le_ceil r
      have hcm : c ≤ m := Nat.ceil_le.mpr (le_of_not_ge hm')
      apply (stride_cost_mono (by exact_mod_cast hc) (by exact_mod_cast hm)).2
      refine mul_nonneg (sub_nonneg.mpr (by exact_mod_cast hcm)) (sub_nonneg.mpr ?_)
      rw [← he, sq, mul_assoc]
      gcongr
      exact le_of_not_ge hm'
  by_cases h : cost f ≤ cost c
  · exact ⟨f, by simp [f], hf, fun m hm => (hnear m hm).elim id (h.trans ·)⟩
  · exact ⟨c, by simp [c], hc, fun m hm => (hnear m hm).elim ((le_of_not_ge h).trans ·) id⟩

end InnerAnalysis
