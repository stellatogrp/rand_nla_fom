import Paper.ApplicationPrimitives
import InnerAnalysis.TotalWork

/-! Accounting through the terminal solve (the paper's affine bound 𝒯δ). -/
namespace GeneralInexactness.Inner
open Finset Real
noncomputable section

/-- The input inequalities need only hold before the terminal solve. -/
theorem sum_solveBudget {β r : ℕ → ℝ} {D floor rate c : ℝ} (K : ℕ)
    (hf : 0 < floor) (hl : 0 < rate) (hD : 1 ≤ D)
    (hr : ∀ k ≤ K, floor ≤ r k) (hb : ∀ k < K, 0 ≤ β (k+1))
    (hβ : ∀ k < K, β (k+1)*r (k+1) ≤ D*r k) (hdrift : ∀ k < K, r (k+1) ≤ D*r k) :
    ∑ k ∈ range (K+1), solveBudget c rate (β k) ≤ workBudget c rate D (β 0) (r 0) floor K := by
  let b := fun k => if k ≤ K then β k else 0
  let v := fun k => r (min k K)
  have hv k : floor ≤ v k := hr _ (min_le_right ..)
  have hb' k : 0 ≤ b (k+1) := by by_cases h : k < K <;> simp [b, h, hb]
  have hβ' k : b (k+1)*v (k+1) ≤ D*v k := by
    by_cases h : k < K
    · simpa [b,v, Nat.succ_le_iff, h, min_eq_left h.le,
        min_eq_left (Nat.succ_le_of_lt h)] using hβ k h
    · simp only [b, Nat.succ_le_iff, if_neg h, zero_mul]
      exact mul_nonneg (by linarith) (hf.le.trans (hv k))
  have hdrift' k : v (k+1) ≤ D*v k := by
    by_cases h : k < K
    · simpa [v, min_eq_left h.le, min_eq_left (Nat.succ_le_of_lt h)] using hdrift k h
    · have hk := le_of_not_gt h
      simpa [v, min_eq_right hk, min_eq_right (hk.trans (Nat.le_succ k))] using
        le_mul_of_one_le_left (hf.le.trans (hr K le_rfl)) hD
  have H := total_work (N := fun k => solveBudget c rate (b k)) hf hv (zero_lt_one.trans_le hD)
    hb' hβ' hdrift' hl le_rfl (fun _ => le_rfl) K
  simp only [v, zero_min, b, Nat.zero_le, if_true] at H
  refine le_trans (le_of_eq (Finset.sum_congr rfl fun k hk => ?_)) H
  simp [Nat.le_of_lt_succ (mem_range.mp hk)]

theorem sum_active {Ω : Type*} (K : Ω → ℕ) (J : ℕ) (f : ℕ → Ω → ℝ)
    (ω : Ω) (h : K ω < J) :
    (∑ k ∈ range J, ({v | k ≤ K v} : Set Ω).indicator (f k) ω) =
    ∑ k ∈ range (K ω+1), f k ω := by
  classical
  symm
  calc
    _ = ∑ k ∈ range (K ω+1), ({v | k ≤ K v} : Set Ω).indicator (f k) ω :=
      sum_congr rfl fun k hk => (Set.indicator_of_mem (s := {v | k ≤ K v}) (Nat.le_of_lt_succ (mem_range.mp hk)) _).symm
    _ = _ := sum_subset (range_mono h) (fun k _ hk => Set.indicator_of_notMem (s := {v | k ≤ K v})
      (fun (h' : k ≤ K ω) => hk (mem_range.mpr (Nat.lt_succ_of_le h'))) _)

end
end GeneralInexactness.Inner
