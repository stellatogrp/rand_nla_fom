import InnerAnalysis.Tightness
import Paper.TightnessDefs

/-! Assemble the primitive iterations of Appendix A into warm-started runs. -/
namespace InnerAnalysis.Tightness
open Paper Real Finset
noncomputable section

/-- At the cold start the Appendix A ratios are the clipped quantities of Section 4. -/
theorem initial_quantities {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x : TrialSequence E) (J : E → E) (p : InnerParams) {δ : ℝ} (hd : 0 ≤ δ) (hC : p.C₀ = 1) :
    clippedResidual J δ (x.w 0) = x.initialResidualSq J δ ∧
    innerBeta p J δ (x.w 0) ((x.atStride p.s).errorSq 0 0) = x.initialRatio J p.σ δ := by
  have hr : clippedResidual J δ (x.w 0) = x.initialResidualSq J δ := by
    unfold clippedResidual TrialSequence.initialResidualSq
    rcases le_total ‖x.w 0-J (x.w 0)‖ δ with h | h
    · rw [max_eq_right h,max_eq_right (pow_le_pow_left₀ (norm_nonneg _) h 2)]
    · rw [max_eq_left h,max_eq_left (pow_le_pow_left₀ hd h 2)]
  refine ⟨hr,?_⟩
  simp only [innerBeta,innerThreshold,TrialSequence.atStride,InnerPath.errorSq,
    mul_zero,hC,one_mul,TrialSequence.initialRatio,← hr,clippedResidual,mul_pow,div_pow]
  rw [show x.z 0 0-(x.w 0-x.y 0 0) = x.z 0 0+x.y 0 0-x.w 0 by abel]
  simp only [div_eq_mul_inv,mul_inv_rev,inv_inv]
  ring

private theorem least_check {P : ℕ → Prop} {j : ℕ} (hj : IsLeast {i | P i} j) :
    firstCheck P = j := by
  classical
  have h : ∃ i, P i := ⟨j,hj.1⟩
  rw [firstCheck,dif_pos h]
  exact le_antisymm (Nat.find_min' h hj.1) (hj.2 (Nat.find_spec h))

/-- The block trace from §4 and the first-passing-check specification in Appendix A
give the same stopping time and total work. -/
theorem counts_of_stopsAt {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x : TrialSequence E) (p : InnerParams) (δ : ℝ) (K : ℕ) (n : ℕ → ℕ)
    (hr : x.stopsAt p.σ δ p.s K n) :
    (x.atStride p.s).Kδ p.σ δ = K ∧
    (x.atStride p.s).work p δ = ∑ k ∈ range (K+1), (p.s:ℝ)*(n k) := by
  have hb k (hk : k ≤ K) : (x.atStride p.s).blocks p.σ δ k = n k := by
    apply least_check
    have he (j : ℕ) : x.z k (p.s*j)-(x.w k-x.y k (p.s*j)) =
        x.z k (p.s*j)+x.y k (p.s*j)-x.w k := by abel
    simpa only [TrialSequence.atStride, passesInner, he, norm_sub_rev (x.w k)] using hr.1 k hk
  have hK : (x.atStride p.s).Kδ p.σ δ = K := by
    apply least_check
    refine ⟨?_,fun j hj => ?_⟩
    · change ‖x.z K (p.s * (x.atStride p.s).blocks p.σ δ K)‖ ≤ δ
      rw [hb K le_rfl]; exact hr.2.2
    · by_contra! h
      change ‖x.z j (p.s * (x.atStride p.s).blocks p.σ δ j)‖ ≤ δ at hj
      rw [hb j h.le] at hj
      exact (hr.2.1 j h).1.not_ge hj
  refine ⟨hK,?_⟩
  simp only [InnerPath.work,hK]
  exact sum_congr rfl (fun k hk => by rw [hb k (Nat.le_of_lt_succ (mem_range.mp hk))])

def quadraticRun (μ q : ℝ) : TrialSequence ℝ :=
  let w := fun k : ℕ => if k = 0 then (1 : ℝ) else 0
  let y := fun k (l : ℕ) => w k / (1+μ) + q^l * (1/μ - w k/(1+μ))
  ⟨w,y,fun k l => μ*y k l⟩

theorem quadratic_run_descent {μ α : ℝ} (hμ : 0 < μ) (hα : 0 < α) :
    let p := quadraticRun μ (√α)
    (∀ k l, p.y k (l+1) = p.y k l -
      (1-√α)/(1+μ)*((1+μ)*p.y k l - p.w k)) ∧ p.contracts α := by
  intro p
  have h : 1+μ ≠ 0 := by linarith
  have first k l : p.y k (l+1) = p.y k l - (1-√α)/(1+μ)*((1+μ)*p.y k l - p.w k) := by
    dsimp [p,quadraticRun]; rw [pow_succ]; field_simp; ring
  refine ⟨first,fun k l => ?_⟩
  have he j : p.z k j + p.y k j - p.w k = (√α)^j * (p.z k 0 + p.y k 0 - p.w k) := by
    change μ*p.y k j+p.y k j-p.w k = _ * (μ*p.y k 0+p.y k 0-p.w k)
    induction j with
    | zero => simp
    | succ j ih =>
      rw [first,pow_succ']
      linear_combination quadratic_step hμ (√α) (p.w k) (p.y k j) + (√α)*ih
  rw [he l,norm_mul,mul_pow,Real.norm_eq_abs,sq_abs,← pow_mul,Nat.mul_comm,pow_mul,sq_sqrt hα.le]

theorem quadratic_run_counts {σ α δ : ℝ} (hσ : 0 < σ) (hs' : σ < 1) (ha : 0 < α)
    (ha' : α < 1) (hd : 0 < δ) (hd' : δ < 1) {s : ℕ} (hs : 0 < s) :
    let p := quadraticRun (1+1/σ) (√α)
    let m := ⌈log (1/δ^2)/(s*log (1/α))⌉₊
    ∃ n, p.stopsAt σ δ s 1 n ∧ ∑ k ∈ range (1+1), s*n k = s*m := by
  intro p m
  let μ := 1+1/σ
  let n : ℕ → ℕ := fun k => if k=0 then 0 else m
  have h₀ := quadratic_first hσ hd'
  change μ*(1/μ) = 1 ∧ δ < μ*(1/μ) ∧ |μ*(1/μ)+1/μ-1| = σ*|1/μ-1| ∧ 1-μ*(1/μ) = 0 at h₀
  have first : p.w 0 = 1 := rfl
  have cold (k : ℕ) : p.y k 0 = 1/μ := by simp [p,quadraticRun,μ]
  have next (l : ℕ) : p.y 1 l = (√α)^l/μ := by simp [p,quadraticRun,μ,div_eq_mul_inv]
  have slope k l : p.z k l = μ*p.y k l := rfl
  have hpass := quadratic_first_passing hσ hs' ha ha' hd hs
  have hend := (quadratic_stop ha ha' hd hs m).2 (by rfl)
  refine ⟨n,⟨fun k hk => ?_, fun k hk => ?_, ?_⟩, ?_⟩
  · interval_cases k
    · refine ⟨Or.inr ?_, fun _ _ => Nat.zero_le _⟩
      simpa only [n,if_pos rfl,mul_zero,slope,cold,first,Real.norm_eq_abs] using h₀.2.2.1.le
    · simpa only [n,one_ne_zero,if_false,slope,next,show p.w 1 = 0 from rfl,sub_zero,
        Real.norm_eq_abs,μ,m] using hpass
  · have hk' : k = 0 := by omega
    subst k
    simp only [n,if_pos rfl,mul_zero,slope,cold,first]
    simp only [h₀.1,norm_one,sub_self,and_true]
    exact ⟨hd',rfl⟩
  · have hz := (quadratic_second hσ hs' (sqrt_pos.2 ha) (s*m)).1
    simpa only [n,one_ne_zero,if_false,slope,next,μ,hz,Real.norm_eq_abs,
      abs_of_nonneg (pow_nonneg (sqrt_nonneg _) _)] using hend
  · simp [n,Finset.sum_range_succ]

theorem quadratic_run_budget {σ α δ a c D : ℝ} {s : ℕ} (hσ : 0 < σ) (ha : 0 < a)
    (hd : 0 < δ) (hd' : δ < 1) (hs : 0 < s) (hc : (s:ℝ) ≤ c) (hD : 1 ≤ D) :
    let μ := 1+1/σ
    let p := quadraticRun μ (√α)
    let J := fun x : ℝ => x/(1+μ)
    let r := p.initialResidualSq J δ
    let B := GeneralInexactness.Inner.workBudget c a D (p.initialRatio J σ δ) r (δ^2) 1
    let W := (s:ℝ)*⌈log (1/δ^2)/(s*a)⌉₊
    0 ≤ B-W ∧ B-W ≤ 2*c+log D/a := by
  intro μ p J r B W
  have hμ : 0 < μ := by dsimp [μ]; positivity
  have hsum : 0 < 1+μ := by linarith
  let R := μ/(1+μ)
  have hR : 0 < R := div_pos hμ hsum
  have hR' : R ≤ 1 := (div_le_one hsum).2 (by linarith)
  have hr : r = max (R^2) (δ^2) := by
    change max (‖1-1/(1+μ)‖^2) (δ^2) = _
    rw [Real.norm_eq_abs,sq_abs,show 1-1/(1+μ)=R by dsimp [R]; field_simp; ring]
  have hi : p.initialRatio J σ δ = 1/r := by
    have hz : p.y 0 0 = 1/μ := by simp [p,quadraticRun]
    have he : p.z 0 0 + p.y 0 0-p.w 0 = 1/μ := by
      change μ*p.y 0 0+p.y 0 0-1=1/μ
      rw [hz,mul_one_div_cancel hμ.ne']; ring
    change ((1+σ)/σ)^2*‖p.z 0 0+p.y 0 0-p.w 0‖^2/r=1/r
    rw [he,Real.norm_eq_abs,sq_abs,← mul_pow,show (1+σ)/σ*(1/μ)=1 by dsimp [μ]; field_simp; ring]
    simp
  have hlogs := quadratic_endpoint hR hR' hd hd'.le
  rw [← hr, max_comm] at hlogs
  have hB : B = 2*c + log D/a + log (1/δ^2)/a := by
    dsimp only [B,GeneralInexactness.Inner.workBudget,GeneralInexactness.Inner.solveBudget]
    rw [hi]; linear_combination hlogs/a
  have hl : 0 ≤ log (1/δ^2) := log_nonneg ((one_le_div (sq_pos_of_pos hd)).2 (by nlinarith))
  have Ho := final_stride_overhead (Nat.cast_pos.2 hs) (div_nonneg hl ha.le)
  have hid : log (1/δ^2)/a/s = log (1/δ^2)/(s*a) := by ring
  rw [hid] at Ho
  change 0 ≤ B - (s:ℝ)*_ ∧ B - (s:ℝ)*_ ≤ _
  rw [hB]
  constructor <;> linarith [div_nonneg (log_nonneg hD) ha.le, Nat.cast_nonneg (α := ℝ) s, Ho.1, Ho.2]

def skewRun (δ : ℝ) : TrialSequence ℂ :=
  let y := fun k (l : ℕ) => if l = 0 then orbit δ k else orbit δ (k+1)
  ⟨orbit δ, y, fun k l => skew δ (y k l)⟩

theorem skew_run_counts {σ α δ : ℝ} (hd : 0 < δ) (ha : 0 < α) (hs : 0 ≤ σ) :
    let p := skewRun δ
    let m := ⌈log 4/log (1+4*δ^2)⌉₊
    p.contracts α ∧ ∃ K, p.stopsAt σ δ 1 K (fun _ => 1) ∧ K+1 = m := by
  intro p m
  have hpos : 0 < m := Nat.ceil_pos.2 (div_pos (log_pos (by norm_num)) (log_pos (by nlinarith [sq_pos_of_pos hd])))
  have he k : skew δ (orbit δ (k+1)) + orbit δ (k+1) = orbit δ k := by
    rw [orbit_step,add_comm]; exact skew_resolves ..
  have hy k : p.y k 1 = orbit δ (k+1) := rfl
  have hz k : p.z k 1 = skew δ (orbit δ (k+1)) := rfl
  have hc k : p.z k 0 = skew δ (orbit δ k) := rfl
  have ex k : p.z k 1 + p.y k 1 - p.w k = 0 := sub_eq_zero.mpr (he k)
  refine ⟨fun k l => ?_, m-1, ⟨fun k hk => ?_,fun k hk => ?_,?_⟩,by omega⟩
  · cases l with
    | zero => simp
    | succ l =>
      change ‖skew δ (orbit δ (k+1)) + orbit δ (k+1) - orbit δ k‖^2 ≤ _
      rw [he]; simp only [sub_self,norm_zero,ne_eq,OfNat.ofNat_ne_zero,not_false_eq_true,zero_pow]
      positivity
  · refine ⟨Or.inr ?_,fun j hj => ?_⟩
    · simp only [one_mul,ex,norm_zero]
      exact mul_nonneg hs (norm_nonneg _)
    · by_contra! h
      have : j = 0 := by omega
      subst j
      change ‖skew δ (orbit δ k)‖ ≤ δ ∨ _ at hj
      have hg : δ < ‖skew δ (orbit δ k)‖ := lt_of_not_ge (fun hh => by
        have H := (skew_stop hd k).1 hh
        change m ≤ k at H; omega)
      rcases hj with H | H
      · exact hg.not_ge H
      · simp only [mul_zero,hc,show p.y k 0 = p.w k from rfl,add_sub_cancel_right,
          sub_self,norm_zero,mul_zero] at H
        linarith
  · simp only [one_mul,hz,hy]
    refine ⟨lt_of_not_ge (fun hh => ?_),(eq_sub_iff_add_eq.mpr ((add_comm ..).trans (he k))),rfl,rfl⟩
    have H := (skew_stop hd (k+1)).1 hh
    change m ≤ k+1 at H; omega
  · simp only [one_mul,hz]
    exact (skew_stop hd _).2 (show m ≤ m-1+1 by omega)

end
end InnerAnalysis.Tightness
