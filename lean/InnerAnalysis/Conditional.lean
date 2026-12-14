import InnerAnalysis.Concentration
import InnerAnalysis.GraphStopping
import InnerAnalysis.GeometricMGF
import Mathlib.Probability.Kernel.CondDistrib

/-! From a contraction conditional on the outer history to the conditional work bounds.
Only the natural-valued check count needs a regular conditional distribution. -/
open MeasureTheory ProbabilityTheory
namespace GeneralInexactness.Inner

variable {Ω : Type*} {F : MeasurableSpace Ω} [m : MeasurableSpace Ω]
  {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- Conditional Markov bound with the history-dependent squared stopping threshold T. -/
theorem conditional_stopping_tail (hm : F ≤ m) {S : Set Ω} (hS : MeasurableSet[m] S)
    {T E B : Ω → ℝ} (hT : StronglyMeasurable[F] T) (ht : ∀ ω, 0 < T ω)
    (hi : Integrable E μ) (he : ∀ᵐ ω ∂μ, 0 ≤ E ω)
    (hfail : ∀ ω ∈ S, T ω ≤ E ω) (hcontract : μ[E | F] ≤ᵐ[μ] B) :
    ∀ᵐ ω ∂μ, (μ⟦S | F⟧) ω ≤ min 1 (B ω / T ω) := by
  let I := S.indicator (fun _ => (1:ℝ))
  have hI : Integrable I μ := (integrable_const _).indicator hS
  have hbound : T*I ≤ᵐ[μ] E := by
    filter_upwards [he] with ω hω
    by_cases hs : ω ∈ S <;> simp [I, hs, hfail, hω]
  have hpos : ∀ ω, 0 ≤ (T*I) ω := by
    intro ω
    by_cases hs : ω ∈ S <;> simp [I, hs, (ht ω).le]
  have hTI : Integrable (T*I) μ := hi.mono' ((hT.mono hm).aestronglyMeasurable.mul hI.1) (by
    filter_upwards [hbound] with ω hω; rwa [Real.norm_of_nonneg (hpos ω)])
  have hone : I ≤ᵐ[μ] fun _ => (1:ℝ) := .of_forall fun ω => by
    by_cases hs : ω ∈ S <;> simp [I, hs]
  have hp := condExp_mono (m := F) hI (integrable_const _) hone
  rw [condExp_const hm] at hp
  filter_upwards [hp, condExp_mono (m := F) hTI hi hbound,
    condExp_mul_of_stronglyMeasurable_left hT hTI hI, hcontract] with ω h₁ h₂ h₃ h₄
  exact le_min h₁ ((le_div_iff₀ (ht ω)).2 (by simpa [h₃, mul_comm] using h₂.trans h₄))

/-- A loop with these conditional survival tails returns almost surely, including
when its initial error ratio depends on the history. No finite check count is assumed. -/
theorem conditional_terminates (hm : F ≤ m) (S : ℕ → Set Ω) (hS : ∀ j, MeasurableSet[m] (S j))
    {β : Ω → ℝ} {q : ℝ} (hq : 0 ≤ q) (hq' : q < 1)
    (tail : ∀ j, ∀ᵐ ω ∂μ, (μ⟦S j | F⟧) ω ≤ min 1 (β ω*q^j)) :
    μ (⋂ j, S j) = 0 := by
  let Z := ⋂ j, S j
  have hz : MeasurableSet[m] Z := MeasurableSet.iInter hS
  have hle : ∀ᵐ ω ∂μ, ∀ j, (μ⟦Z | F⟧) ω ≤ β ω*q^j := by
    apply ae_all_iff.mpr
    intro j
    have h := condExp_mono (m := F) (μ := μ) ((integrable_const (1:ℝ)).indicator hz)
      ((integrable_const (1:ℝ)).indicator (hS j))
      (.of_forall fun ω => by
        by_cases hz' : ω ∈ Z
        · simp [hz', Set.iInter_subset S j hz']
        · simp [hz', Set.indicator_nonneg])
    filter_upwards [h, tail j] with ω hz' ht using hz'.trans (ht.trans (min_le_right ..))
  have hzero : (μ⟦Z | F⟧) ≤ᵐ[μ] 0 := by
    filter_upwards [hle] with ω hw
    exact le_of_tendsto_of_tendsto' tendsto_const_nhds
      (by simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hq hq').const_mul (β ω)) hw
  apply (measureReal_eq_zero_iff (by finiteness)).1
  apply le_antisymm _ measureReal_nonneg
  rw [← integral_indicator_one hz, ← integral_condExp hm]
  change (∫ ω, (μ⟦Z | F⟧) ω ∂μ) ≤ 0
  simpa using integral_mono_ae integrable_condExp (integrable_zero Ω ℝ μ) hzero

/-- Apply the conditional contraction at the j-th stride check to a live graph pair.
The initial squared residual E₀ is known at the start of the solve. -/
theorem conditional_graph_tail {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (hm : F ≤ m) {S : Set Ω} (hS : MeasurableSet[m] S) {J : H → H} (hJ : OuterConvergence.Firm J)
    {σ τ C α : ℝ} (hs : 0 < σ) (hτ : 0 < τ) (s j : ℕ) (w y d : Ω → H) (E₀ : Ω → ℝ)
    (hg : ∀ ω ∈ S, J (d ω+y ω) = y ω)
    (hf : ∀ ω ∈ S, ¬passes σ τ (w ω) (y ω) (d ω))
    (ht : StronglyMeasurable[F] (fun ω => (threshold J σ τ (w ω))^2))
    (hi : Integrable (fun ω => ‖d ω-(w ω-y ω)‖^2) μ)
    (hc : μ[fun ω => ‖d ω-(w ω-y ω)‖^2 | F] ≤ᵐ[μ] fun ω => C*α^(s*j)*E₀ ω) :
    ∀ᵐ ω ∂μ, (μ⟦S | F⟧) ω ≤
      min 1 ((C*E₀ ω/(threshold J σ τ (w ω))^2)*(α^s)^j) := by
  have hpos ω := threshold_pos (J := J) hs hτ (w ω)
  have H := conditional_stopping_tail hm hS ht
    (fun ω => sq_pos_of_pos (hpos ω)) hi (.of_forall fun _ => sq_nonneg _)
    (fun ω h => pow_le_pow_left₀ (hpos ω).le (failure_of_graph hJ hs (hg ω h) (hf ω h)).le 2) hc
  filter_upwards [H] with ω h
  convert h using 3; rw [pow_mul]; ring

/-- Finite inner termination from the conditional contraction itself. The candidate
sequence is indexed by stride checks and may continue after the first passing pair. -/
theorem graph_loop_returns {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (hm : F ≤ m) {J : H → H} (hJ : OuterConvergence.Firm J) {σ τ C α : ℝ}
    (hs : 0 < σ) (hτ : 0 < τ) (ha : 0 < α) (ha' : α < 1) {s : ℕ} (hs' : 0 < s)
    (w : Ω → H) (y d : ℕ → Ω → H) (E₀ : Ω → ℝ)
    (meas : ∀ j, MeasurableSet[m] {ω | ¬passes σ τ (w ω) (y j ω) (d j ω)})
    (hg : ∀ j ω, J (d j ω + y j ω) = y j ω)
    (ht : StronglyMeasurable[F] (fun ω => (threshold J σ τ (w ω))^2))
    (hi : ∀ j, Integrable (fun ω => ‖d j ω-(w ω-y j ω)‖^2) μ)
    (hc : ∀ j, μ[fun ω => ‖d j ω-(w ω-y j ω)‖^2 | F] ≤ᵐ[μ]
      fun ω => C*α^(s*j)*E₀ ω) : ∀ᵐ ω ∂μ, ∃ j, passes σ τ (w ω) (y j ω) (d j ω) := by
  have H := conditional_terminates hm _ meas (pow_nonneg ha.le s) (pow_lt_one₀ ha.le ha' hs'.ne')
    (fun j => conditional_graph_tail hm (meas j) hJ hs hτ s j w (y j) (d j) E₀
      (fun ω _ => hg j ω) (fun _ h => h) ht (hi j) (hc j))
  rw [ae_iff]
  convert H using 2
  ext ω
  simp

private lemma conditional_law_tail (hm : F ≤ m) {N : Ω → ℕ} (hmN : Measurable[m] N)
    {β : Ω → ℝ} {q : ℝ} (ht : ∀ j : ℕ, ∀ᵐ ω ∂μ, (μ⟦{v | j < N v} | F⟧) ω ≤ min 1 (β ω*q^j)) :
    ∀ᵐ ω ∂μ, ∀ j : ℕ, (@condDistrib Ω Ω ℕ _ _ _ m F N id μ _ ω).real (Set.Ioi j) ≤
      min 1 (β ω*q^j) := by
  apply ae_all_iff.mpr
  intro j
  have h := condDistrib_ae_eq_condExp (μ := μ) (measurable_id'' hm) hmN (measurableSet_Ioi (a := j))
  rw [MeasurableSpace.comap_id] at h
  filter_upwards [h, ht j] with ω he hω
  exact he.le.trans hω

omit [IsProbabilityMeasure μ] in
/-- Truncating the number of checks preserves a conditional geometric tail. -/
theorem truncated_conditional_tail {N : Ω → ℕ} {β : Ω → ℝ} {q : ℝ} (hq : 0 ≤ q)
    (hb : ∀ᵐ ω ∂μ, 0 ≤ β ω)
    (ht : ∀ j, ∀ᵐ ω ∂μ, (μ⟦{v | j < N v} | F⟧) ω ≤ min 1 (β ω*q^j)) (n j : ℕ) :
    ∀ᵐ ω ∂μ, (μ⟦{v | j < min (N v) n} | F⟧) ω ≤ min 1 (β ω*q^j) := by
  by_cases hj : j < n
  · simpa only [lt_min_iff, hj, and_true] using ht j
  · rw [show {v | j < min (N v) n} = ∅ by ext; simp [hj]]
    filter_upwards [hb] with ω hω
    simp [mul_nonneg hω (pow_nonneg hq _)]

theorem conditional_checks (hm : F ≤ m) {N : Ω → ℕ} (hmN : Measurable[m] N)
    (hi : Integrable (fun ω => (N ω : ℝ)) μ) {β : Ω → ℝ} {q : ℝ}
    (hβ : ∀ᵐ ω ∂μ, 0 ≤ β ω) (hq : 0 < q) (hq' : q < 1)
    (ht : ∀ j : ℕ, ∀ᵐ ω ∂μ, (μ⟦{v | j < N v} | F⟧) ω ≤ min 1 (β ω*q^j)) :
    ∀ᵐ ω ∂μ, (μ[fun v => (N v : ℝ) | F]) ω ≤ cutoff (β ω) q + 1/(1-q) := by
  have h := condExp_ae_eq_integral_condDistrib (measurable_id'' hm) hmN.aemeasurable
    (f := fun n : ℕ => (n:ℝ)) (by fun_prop) hi
  rw [MeasurableSpace.comap_id] at h
  filter_upwards [h, hβ, conditional_law_tail hm hmN ht] with ω he hb hh
  rw [he]; exact expected_checks _ id measurable_id hb hq hq' hh

/-- With a = log(1/α) and N in blocks of s, this is the conditional moment
bound needed in the stopped exponential process. -/
theorem conditional_work_mgf (hm : F ≤ m) {N : Ω → ℕ} (hmN : Measurable[m] N)
    {β : Ω → ℝ} {a s θ : ℝ} (hβ : ∀ᵐ ω ∂μ, 0 ≤ β ω)
    (ha : 0 < a) (hs : 0 < s) (hθ : 0 < θ) (hθa : θ < a)
    (hi : Integrable (fun ω => Real.exp (s*θ)^(N ω)) μ)
    (ht : ∀ j : ℕ, ∀ᵐ ω ∂μ, (μ⟦{v | j < N v} | F⟧) ω ≤ min 1 (β ω*Real.exp (-(s*a))^j)) :
    ∀ᵐ ω ∂μ, (μ[fun v => Real.exp (s*θ)^(N v) | F]) ω ≤
      Real.exp (s*θ*(cutoff (β ω) (Real.exp (-(s*a))) + 1/(1-Real.exp (-(s*a)))) +
        θ^2/(2*a*(a-θ))) := by
  let b := Real.exp (s*θ)
  let q := Real.exp (-(s*a))
  have hb : 1 < b := Real.one_lt_exp_iff.mpr (mul_pos hs hθ)
  have hq : b*q < 1 := by
    dsimp [b,q]; rw [← Real.exp_add, Real.exp_lt_one_iff]; nlinarith [mul_lt_mul_of_pos_left hθa hs]
  have h := condExp_ae_eq_integral_condDistrib (measurable_id'' hm) hmN.aemeasurable
    (f := fun n : ℕ => b^n) (by fun_prop) hi
  rw [MeasurableSpace.comap_id] at h
  filter_upwards [h, hβ, conditional_law_tail hm hmN ht] with ω he hβ' hh
  rw [he]
  have h₁ := (stopping_mgf _ id measurable_id hb (Real.exp_pos _) hq hβ' hh).2
  have h₂ := InnerAnalysis.geometric_centered_mgf ha hs hθ.le hθa
  rw [mul_comm (1-_) _, mul_comm (Real.exp (-(s*a))) _] at h₂
  refine h₁.trans ((mul_le_mul_of_nonneg_left h₂ (Real.rpow_nonneg (y := cutoff (β ω) q) (Real.exp_pos _).le)).trans_eq ?_)
  rw [Real.rpow_def_of_pos (Real.exp_pos _), Real.log_exp, ← Real.exp_add]
  congr 1; ring

end GeneralInexactness.Inner
