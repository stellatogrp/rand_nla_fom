import InnerAnalysis.GraphStopping
import InnerAnalysis.Tightness

/-! The three phases of the prescribed-count example in Appendix A. -/
namespace GeneralInexactness.Inner
open Real Finset
noncomputable section

/-- Parameters for any prescribed one-iteration residual factor q and stride s. -/
theorem prescribed_parameters {σ q : ℝ} (hs : 0 < σ) (hq : 0 < q) (hq' : q < 1)
    {s : ℕ} (hstride : 0 < s) :
    ∃ μ ρ : ℝ, 1+1/σ ≤ μ ∧ 0 < ρ ∧ ρ ≤ q ∧ ρ^s*μ^2=1 := by
  let b := max (1+1/σ) (1/q)
  have hμ : 1+1/σ ≤ b := le_max_left ..
  have h₁ : 1 ≤ b := (le_add_of_nonneg_right (one_div_pos.2 hs).le).trans hμ
  have hb : 0 < b := zero_lt_one.trans_le h₁
  have h₁q : 1 / b ≤ q := (div_le_iff₀ hb).2 (by
    have H := mul_le_mul_of_nonneg_left (le_max_right (1+1/σ) (1/q)) hq.le
    rw [show q*(1/q)=1 by field_simp] at H; exact H)
  refine ⟨b^s,(1/b)^2,hμ.trans ?_,by positivity,?_,?_⟩
  · simpa using pow_le_pow_right₀ h₁ (show 1 ≤ s from hstride)
  · nlinarith [mul_nonneg (show 0 ≤ 1/b by positivity) (sub_nonneg.mpr (h₁q.trans hq'.le))]
  · rw [←pow_mul,Nat.mul_comm,pow_mul,one_div,inv_pow,inv_pow,inv_mul_cancel₀ (by positivity)]

/-- Exact phase. Cold initialization is already the exact pair. A warm solve
first fails at (w,μw) and returns the exact pair after one block. -/
theorem prescribed_exact_phase {σ δ μ : ℝ} (hs : 0 < σ) (hδ : δ < 1) (hμ : 1 < μ) (j : ℕ) :
    let v := (1+μ)^j
    let w := (1+μ)^(j+1)
    ¬passes σ δ w w (μ*w) ∧ passes σ δ w v (μ*v) ∧ δ < |μ*v| ∧ w-μ*v = v := by
  intro v w
  have hv : 1 ≤ v := one_le_pow₀ (by linarith)
  have hw : w = v*(1+μ) := pow_succ ..
  have hz : 1 < μ*v := lt_of_lt_of_le hμ (le_mul_of_one_le_right (by linarith) hv)
  have hzw : 1 < μ*w := by nlinarith [mul_pos (by linarith : 0 < μ) (by nlinarith : 0 < w-v)]
  have hi : μ*v-(w-v) = 0 := by rw [hw]; ring
  refine ⟨by simp only [passes,sub_self,sub_zero,norm_zero,mul_zero,Real.norm_eq_abs,abs_of_pos (by linarith : 0 < μ*w),not_or]; exact ⟨(hδ.trans hzw).not_ge,by linarith⟩, Or.inr ?_,by simpa [abs_of_pos (by linarith : 0 < μ*v)] using hδ.trans hz, ?_⟩
  · rw [hi,norm_zero]; positivity
  · linarith

/-- At w=1 the warm residual μ contracts to 1/μ after s inner iterations.
This pair passes the relative test and sends the next outer state to zero. -/
theorem prescribed_unit_phase {σ δ μ ρ : ℝ} {s : ℕ} (hs : 0 < σ) (hδ : δ < 1)
    (hμ : 1+1/σ ≤ μ) (hρ : ρ^s*μ^2 = 1) :
    ¬passes σ δ 1 1 μ ∧ (1+ρ^s*μ)/(1+μ) = 1/μ ∧
      passes σ δ 1 (1/μ) 1 ∧ δ < |(1:ℝ)| ∧ (1:ℝ)-1 = 0 := by
  have hm : 1 < μ := by have := one_div_pos.2 hs; linarith
  have hy : 0 < 1/μ := one_div_pos.2 (by linarith)
  have hy' : 1/μ < 1 := (div_lt_one (by linarith)).2 hm
  refine ⟨by simp [passes,Real.norm_eq_abs,abs_of_pos (by linarith : 0 < μ),not_le.mpr (hδ.trans hm),
    (by linarith : ¬μ ≤ 0)], by field_simp; nlinarith, Or.inr ?_,by simpa using hδ,by norm_num⟩
  rw [Real.norm_eq_abs,Real.norm_eq_abs,sub_sub_cancel, abs_of_pos hy,abs_of_pos (sub_pos.2 hy')]
  have H := mul_le_mul_of_nonneg_left hμ hs.le
  field_simp at H ⊢
  linarith

/-- At the final state w=0 the slopes are √α^(s j) and only the terminal test
can pass. The m−1 intermediate solves take one block apiece. -/
theorem prescribed_final {σ δ α μ : ℝ} (hs : 0 < σ) (hs' : σ < 1)
    (hd : 0 < δ) (ha : 0 < α) (ha' : α < 1) (hμ : 1 < μ) {s : ℕ}
    (hs₀ : 0 < s) (j : ℕ) :
    let z := √α^(s*j)
    passes σ δ 0 (z/μ) z ↔ ⌈log (1/δ^2)/(s*log (1/α))⌉₊ ≤ j := by
  intro z
  have hz : 0 < z := pow_pos (sqrt_pos.2 ha) _
  have hy : 0 < z/μ := div_pos hz (by linarith)
  simp only [passes,Real.norm_eq_abs,zero_sub,sub_neg_eq_add,abs_neg,abs_of_pos hz,abs_of_pos hy,abs_of_pos (add_pos hz hy),
    show ¬z+z/μ ≤ σ*(z/μ) by linarith [mul_lt_mul_of_pos_right hs' hy],or_false]
  exact InnerAnalysis.Tightness.quadratic_stop ha ha' hd hs₀ j

theorem prescribed_work (m s L : ℕ) (hm : 0 < m) :
    ∑ k ∈ range (m+1), (if k=0 then 0 else if k=m then s*L else s) = (m-1)*s + s*L := by
  obtain ⟨n,rfl⟩ := Nat.exists_eq_succ_of_ne_zero hm.ne'
  rw [sum_range_succ,sum_range_succ']
  simp only [Nat.succ_ne_zero,if_false,if_pos,Nat.succ.injEq,Nat.succ_sub_one]
  have H := Finset.sum_congr (s₁ := range n) (s₂ := range n) (g := fun _ ↦ s) rfl
    (fun k hk ↦ if_neg (ne_of_lt (mem_range.mp hk)) : ∀ k ∈ range n, (if k=n then s*L else s) = s)
  simp_all

end
end GeneralInexactness.Inner
