import InnerAnalysis.Accounting
import InnerAnalysis.GraphStopping
import InnerAnalysis.WarmSharp
import OuterConvergence.Relaxation

/-! Deterministic inner iterations, including the cold solve and the terminal solve. -/
namespace GeneralInexactness.Inner
open OuterConvergence Finset
noncomputable section
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def clippedSq (J : E → E) (τ : ℝ) (w : E) := (max ‖OuterConvergence.residual J w‖ τ)^2
def initialRatio (J : E → E) (σ τ C : ℝ) (w y d : E) :=
  C * ‖d-(w-y)‖^2 / (threshold J σ τ w)^2
def warmD (σ C : ℝ) := C*((1+σ)/σ)^2*warmFactorSq σ

private theorem warmD_ge {σ C : ℝ} (hs : 0 < σ) (hs' : σ < 1) (hC : 1 ≤ C) :
    1 ≤ 1/(1-σ^2) ∧ 1/(1-σ^2) ≤ warmD σ C := by
  have hpos : 0 < 1-σ^2 := by nlinarith [mul_pos (sub_pos.mpr hs') (show 0 < 1+σ by linarith)]
  have h₁ : 1 ≤ 1/(1-σ^2) := (le_div_iff₀ hpos).2 (by nlinarith [sq_nonneg σ])
  have h₂ := warm_dominates_drift hs hs'
  have hs₁ : 1 ≤ (1+σ)/σ := (le_div_iff₀ hs).2 (by linarith)
  have hs₂ : 1 ≤ ((1+σ)/σ)^2 := by nlinarith [sq_nonneg ((1+σ)/σ-1)]
  exact ⟨h₁,h₂.trans (le_mul_of_one_le_left (by linarith) (one_le_mul_of_one_le_of_one_le hC hs₂))⟩

/-- Both amortization hypotheses follow from an accepted update that reuses its pair. -/
theorem warm_accounting {J : E → E} (F : Firm J) {w y d : E} {σ τ C : ℝ}
    (hs : 0 < σ) (hs' : σ < 1) (hτ : 0 < τ) (hC : 1 ≤ C) (h : Accepted J σ w y d) :
    initialRatio J σ τ C (w-d) y d * clippedSq J τ (w-d) ≤ warmD σ C * clippedSq J τ w ∧
    clippedSq J τ (w-d) ≤ warmD σ C * clippedSq J τ w := by
  have H := accepted_drift h F hs hs'
  have hr : ‖OuterConvergence.residual J w‖^2 ≤ clippedSq J τ w :=
    pow_le_pow_left₀ (norm_nonneg _) (le_max_left ..) 2
  have hτ' : τ^2 ≤ clippedSq J τ w := pow_le_pow_left₀ hτ.le (le_max_right ..) 2
  have hD := warmD_ge hs hs' hC
  have hp : 0 < 1-σ^2 := by nlinarith [mul_pos (sub_pos.mpr hs') (show 0 < 1+σ by linarith)]
  have hg : 0 ≤ warmFactorSq σ := by linarith [warm_dominates_drift hs hs']
  have hmax : 0 < max ‖OuterConvergence.residual J (w-d)‖ τ := lt_max_of_lt_right hτ
  constructor
  · have hident : d-((w-d)-y) = d+y-(w-d) := by abel
    rw [initialRatio,hident,threshold,clippedSq]
    calc
      _ = (C*((1+σ)/σ)^2)*‖d+y-(w-d)‖^2 := by field_simp
      _ ≤ (C*((1+σ)/σ)^2)*(warmFactorSq σ*clippedSq J τ w) :=
        mul_le_mul_of_nonneg_left (H.1.trans (mul_le_mul_of_nonneg_left hr hg)) (by positivity)
      _ = _ := by unfold warmD; ring
  · rcases le_total ‖OuterConvergence.residual J (w-d)‖ τ with hx | hx
    · simpa [clippedSq, max_eq_right hx] using hτ'.trans (le_mul_of_one_le_left
        (sq_nonneg (max ‖OuterConvergence.residual J w‖ τ)) (hD.1.trans hD.2))
    · rw [clippedSq, max_eq_left hx]
      have H' := (le_div_iff₀ hp).2 (by linarith : ‖OuterConvergence.residual J (w-d)‖^2*(1-σ^2) ≤
        ‖OuterConvergence.residual J w‖^2)
      calc
        _ ≤ 1/(1-σ^2) * ‖OuterConvergence.residual J w‖^2 := H'.trans_eq (by ring)
        _ ≤ warmD σ C * clippedSq J τ w := mul_le_mul hD.2 hr (sq_nonneg _) (by linarith [hD.1,hD.2])

/-- The same two inequalities feed deterministic, expected and high-probability work. -/
structure WorkRule (J : E → E) (σ τ C θ D : ℝ) : Prop where
  one_le : 1 ≤ D
  step : ∀ {w y d}, Accepted J σ w y d →
    initialRatio J σ τ C (w-θ • d) y d * clippedSq J τ (w-θ • d) ≤ D * clippedSq J τ w ∧
    clippedSq J τ (w-θ • d) ≤ D * clippedSq J τ w

theorem warm_rule {J : E → E} (F : Firm J) {σ τ C : ℝ} (hs : 0 < σ) (hs' : σ < 1)
    (hτ : 0 < τ) (hC : 1 ≤ C) : WorkRule J σ τ C 1 (warmD σ C) :=
  ⟨(warmD_ge hs hs' hC).1.trans (warmD_ge hs hs' hC).2, fun h => by
    simpa only [one_smul] using warm_accounting F hs hs' hτ hC h⟩

theorem relaxed_rule {J : E → E} (F : Firm J) {σ τ C θ : ℝ} (hs : 0 < σ) (hs' : σ < 1)
    (hτ : 0 < τ) (hC : 1 ≤ C) (ht : 0 < θ) :
    WorkRule J σ τ C θ ((1+σ)^2*C*((σ+θ)/(1-σ))^2/σ^2) := by
  let G := (σ+θ)/(1-σ)
  let H := 1+θ/(1-σ)
  let D := (1+σ)^2*C*G^2/σ^2
  have hH : 1 ≤ H := le_add_of_nonneg_right (div_nonneg ht.le (by linarith))
  have hD : H^2 ≤ D := relaxed_constants hC hs hs' ht
  have hD' : 1 ≤ D := by nlinarith only [hH,hD,sq_nonneg (H-1)]
  refine ⟨hD',fun {w y d} h => ?_⟩
  obtain ⟨he,hr⟩ := h.relaxed_drift F hs.le hs' ht.le
  let v := w-θ • d
  have hpos : 0 < max ‖OuterConvergence.residual J v‖ τ := lt_max_of_lt_right hτ
  have hb : ‖OuterConvergence.residual J w‖^2 ≤ clippedSq J τ w :=
    pow_le_pow_left₀ (norm_nonneg _) (le_max_left ..) 2
  constructor
  · change initialRatio J σ τ C v y d * clippedSq J τ v ≤ D * clippedSq J τ w
    rw [initialRatio,threshold,clippedSq,show d-(v-y) = d+y-v by abel]
    calc
      _ = (C*((1+σ)/σ)^2)*‖d+y-v‖^2 := by field_simp
      _ ≤ (C*((1+σ)/σ)^2)*(G^2*clippedSq J τ w) := by
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        exact (pow_le_pow_left₀ (norm_nonneg _) he 2).trans ((mul_pow ..).le.trans (by gcongr))
      _ = _ := by dsimp [D]; ring
  · change clippedSq J τ v ≤ D*clippedSq J τ w
    rcases le_total ‖OuterConvergence.residual J v‖ τ with hv | hv
    · rw [clippedSq,max_eq_right hv]
      exact (pow_le_pow_left₀ hτ.le (le_max_right ..) 2).trans
        (le_mul_of_one_le_left (sq_nonneg _) hD')
    · rw [clippedSq,max_eq_left hv]
      exact (pow_le_pow_left₀ (norm_nonneg _) hr 2).trans ((mul_pow ..).le.trans
        (mul_le_mul hD hb (sq_nonneg _) (by linarith)))

/-- n k counts blocks of s inner iterations at solve k. Only the first K accepted
updates must warm-start the next solve. The terminal solve is included in the sum. -/
theorem deterministic_total {J : E → E} (F : Firm J) {σ τ α C θ D : ℝ}
    (rule : WorkRule J σ τ C θ D)
    (hs : 0 < σ) (hτ : 0 < τ) (ha : 0 < α) (ha' : α < 1)
    (hC : 1 ≤ C) {s : ℕ} (hstride : 0 < s) (K : ℕ)
    (w : ℕ → E) (y d : ℕ → ℕ → E) (n : ℕ → ℕ)
    (graph : ∀ k ≤ K, ∀ j, J (d k j+y k j) = y k j)
    (contract : ∀ k ≤ K, ∀ j, ‖d k j-(w k-y k j)‖^2 ≤ C*α^(s*j)*‖d k 0-(w k-y k 0)‖^2)
    (first : ∀ k ≤ K, ∀ j, passes σ τ (w k) (y k j) (d k j) → n k ≤ j)
    (accept : ∀ k < K, Accepted J σ (w k) (y k (n k)) (d k (n k)))
    (update : ∀ k < K, w (k+1) = w k - θ • d k (n k))
    (warm : ∀ k < K, y (k+1) 0 = y k (n k) ∧ d (k+1) 0 = d k (n k)) :
    let β := fun k ↦ initialRatio J σ τ C (w k) (y k 0) (d k 0)
    let rate := Real.log (1/α)
    ∑ k ∈ range (K+1), (s:ℝ)*(n k) ≤ s*⌈max (Real.log (β 0)) 0 / (s*rate)⌉₊ +
      K*(s+Real.log D/rate) + Real.log (clippedSq J τ (w 0)/τ^2)/rate := by
  intro β rate
  have hl : 0 < rate := Real.log_pos ((one_lt_div ha).2 ha')
  have hsr : 0 < (s:ℝ)*rate := mul_pos (Nat.cast_pos.2 hstride) hl
  have hper k (hk : k ≤ K) : n k ≤ ⌈max (Real.log (β k)) 0 / (s*rate)⌉₊ := by
    obtain ⟨j,hj,H⟩ := deterministic_graph_stopping F hs hτ ha ha' (by linarith : 0 ≤ C)
      (w k) s hstride _ _ (graph k hk) (contract k hk)
    exact (first k hk j H).trans hj
  have hbudget k (hk : k ≤ K) : s*(n k:ℝ) ≤ solveBudget s rate (β k) := by
    have hc := (Nat.ceil_lt_add_one (div_nonneg (le_max_right (Real.log (β k)) 0) hsr.le)).le
    have hcast : (n k:ℝ) ≤ _ := Nat.cast_le.mpr (hper k hk)
    have H := mul_le_mul_of_nonneg_left (hcast.trans hc) (Nat.cast_nonneg s : (0:ℝ) ≤ s)
    apply H.trans_eq
    dsimp [solveBudget]; field_simp; ring
  have hacc k (hk : k < K) := rule.step (accept k hk)
  have hβnon k : 0 ≤ β k := by dsimp [β,initialRatio]; positivity
  have hsum := sum_solveBudget (β := β) (r := fun k ↦ clippedSq J τ (w k)) (c := (s:ℝ)) K
    (sq_pos_of_pos hτ) hl rule.one_le
    (fun k _ ↦ pow_le_pow_left₀ hτ.le (le_max_right ..) 2) (fun k _ ↦ hβnon _)
    (fun k hk ↦ by simpa [β,update k hk,(warm k hk).1,(warm k hk).2] using (hacc k hk).1)
    (fun k hk ↦ by simpa [update k hk] using (hacc k hk).2)
  rw [sum_range_succ'] at hsum ⊢
  have H := sum_le_sum (s := range K) (fun k hk ↦ hbudget (k+1) (mem_range.mp hk))
  have hc := mul_le_mul_of_nonneg_left (Nat.cast_le.mpr (hper 0 (Nat.zero_le K))) (Nat.cast_nonneg s : (0:ℝ) ≤ s)
  dsimp only [workBudget] at hsum
  linarith

end
end GeneralInexactness.Inner
