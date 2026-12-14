import InnerAnalysis.Accounting
import InnerAnalysis.Conditional
import Mathlib.Probability.Process.Filtration

/-! High-probability total work with the realized number of accepted updates. -/
namespace GeneralInexactness.Inner
open MeasureTheory ProbabilityTheory Finset Real

variable {Ω : Type*} {F : MeasurableSpace Ω} [m : MeasurableSpace Ω] {μ : Measure Ω}
  [IsProbabilityMeasure μ]

/-- Normalize an exponential increment while active and set it to one after stopping. -/
private theorem normalize_active (hm : F ≤ m) {S : Set Ω} (hS : MeasurableSet[F] S)
    {A V : Ω → ℝ} (hA : StronglyMeasurable[F] A) (hpos : ∀ ω, 0 ≤ A ω) (hV : Integrable V μ)
    (h : ∀ᵐ ω ∂μ, (μ[V | F]) ω ≤ exp (A ω)) :
    let Y := S.indicator (fun ω => exp (-A ω)*V ω) + Sᶜ.indicator 1
    Integrable Y μ ∧ μ[Y | F] ≤ᵐ[μ] 1 := by
  intro Y
  let f := fun ω => exp (-A ω)
  have hf : StronglyMeasurable[F] f := continuous_exp.comp_stronglyMeasurable hA.neg
  have hi : Integrable (f*V) μ := hV.bdd_mul (c := 1) ((hf.mono hm).aestronglyMeasurable)
    (.of_forall fun ω => by simpa [f, Real.norm_eq_abs] using hpos ω)
  have h₁ := hi.indicator (hm _ hS)
  have h₂ : Integrable (Sᶜ.indicator (1 : Ω → ℝ)) μ := (integrable_const 1).indicator (hm _ hS.compl)
  refine ⟨h₁.add h₂, ?_⟩
  filter_upwards [condExp_add h₁ h₂ F, condExp_indicator hi hS,
    condExp_mul_of_stronglyMeasurable_left hf hi hV,
    condExp_indicator (μ := μ) (integrable_const (1:ℝ)) hS.compl, h] with ω hsum hInd hmul hc hω
  change (μ[S.indicator (f*V) + Sᶜ.indicator (fun _ => 1) | F]) ω ≤ 1
  change (μ[S.indicator (f*V) + Sᶜ.indicator (fun _ => 1) | F]) ω = _ at hsum
  rw [condExp_const hm] at hc
  change (μ[Sᶜ.indicator (1 : Ω → ℝ) | F]) ω = Sᶜ.indicator (fun _ => 1) ω at hc
  rw [hsum, Pi.add_apply, hInd, hc]
  by_cases hs : ω ∈ S
  · rw [Set.indicator_of_mem hs, Set.indicator_of_notMem (Set.notMem_compl_iff.mpr hs), add_zero, hmul]
    simpa [f, exp_neg] using (mul_le_mul_of_nonneg_left hω (exp_pos (-(A ω))).le)
  · simp [hs]

/-- Per-solve budget in the notation r=log(1/α), q=exp(-s r)=α^s. -/
private lemma cutoff_budget {s a : ℝ} (hs : 0 < s) (ha : 0 < a) (β : ℝ) :
    s*(cutoff β (exp (-(s*a))) + 1/(1-exp (-(s*a)))) =
    solveBudget (s/(1-exp (-(s*a)))) a β := by
  unfold cutoff solveBudget
  rw [log_exp]; field_simp; ring

/-- Both probability bounds of thm:total-inner-work-concentration.
N counts blocks of s iterations, r is the clipped squared residual, and J=Kδ⁺+1. -/
theorem total_work_concentration (𝓕 : Filtration ℕ m) (K : Ω → ℕ) (J : ℕ)
    (hK : ∀ᵐ ω ∂μ, K ω < J) (hJ : 0 < J) (live : ∀ k, MeasurableSet[𝓕 k] {ω | k ≤ K ω})
    (N : ℕ → Ω → ℕ) (hN : ∀ k, Measurable[𝓕 (k+1)] (N k)) (β r : ℕ → Ω → ℝ)
    (hmβ : ∀ k, Measurable[𝓕 k] (β k)) (hb : ∀ k ω, 0 ≤ β k ω)
    {a s D floor u : ℝ} (ha : 0 < a) (hs : 0 < s) (hD : 1 ≤ D) (hf : 0 < floor) (hu : 0 < u)
    (warm : ∀ᵐ ω ∂μ, (∀ k ≤ K ω, floor ≤ r k ω) ∧
      ∀ k < K ω, β (k+1) ω*r (k+1) ω ≤ D*r k ω ∧ r (k+1) ω ≤ D*r k ω)
    (htail : ∀ k j, ∀ᵐ ω ∂μ, (μ⟦{v | j < N k v} | 𝓕 k⟧) ω ≤ min 1 (β k ω*exp (-(s*a))^j)) :
    let B := fun ω => workBudget (s/(1-exp (-(s*a)))) a D (β 0 ω) (r 0 ω) floor (K ω)
    let W := fun ω => ∑ k ∈ range (K ω+1), s*(N k ω)
    μ.real {ω | B ω + (sqrt (2*J*u)+u)/a < W ω} ≤ exp (-u) ∧
    μ.real {ω | B ω + ((K ω : ℝ)+1+4*u)/(2*a) < W ω} ≤ exp (-u) := by
  classical
  intro B W
  let Wn n ω := ∑ k ∈ range (K ω+1), s*((min (N k ω) n : ℕ) : ℝ)
  have limit (t : Ω → ℝ) (h : ∀ n, μ.real {ω | t ω < Wn n ω} ≤ exp (-u)) :
      μ.real {ω | t ω < W ω} ≤ exp (-u) := by
    let E n := {ω | t ω < Wn n ω}
    have hm : Monotone E := by
      intro i j hij ω (hx : t ω < Wn i ω)
      change t ω < Wn j ω
      exact hx.trans_le (sum_le_sum fun k _ => by gcongr)
    have cover : {ω | t ω < W ω} ⊆ ⋃ n, E n := by
      intro ω hω
      let n := (range (K ω+1)).sup (fun k => N k ω)
      have he : Wn n ω = W ω := sum_congr rfl fun k hk => by
        rw [min_eq_left (Finset.le_sup (f := fun i => N i ω) hk)]
      exact Set.mem_iUnion.mpr ⟨n, by simpa only [E,Set.mem_setOf_eq,he] using hω⟩
    have hμ : μ {ω | t ω < W ω} ≤ ENNReal.ofReal (exp (-u)) := by
      apply (measure_mono cover).trans
      rw [hm.measure_iUnion]
      exact iSup_le fun n => (ENNReal.le_ofReal_iff_toReal_le (measure_ne_top μ (E n))
        (exp_pos _).le).2 (h n)
    exact (ENNReal.le_ofReal_iff_toReal_le (measure_ne_top μ _) (exp_pos _).le).1 hμ
  suffices H : ∀ n, μ.real {ω | B ω + (sqrt (2*J*u)+u)/a < Wn n ω} ≤ exp (-u) ∧
      μ.real {ω | B ω + ((K ω : ℝ)+1+4*u)/(2*a) < Wn n ω} ≤ exp (-u) from
    ⟨limit _ (fun n => (H n).1), limit _ (fun n => (H n).2)⟩
  intro n
  let Nm k ω := min (N k ω) n
  have hNm k : Measurable[𝓕 (k+1)] (Nm k) := (hN k).min measurable_const
  let q := exp (-(s*a))
  let S k := {ω | k ≤ K ω}
  let T k ω := solveBudget (s/(1-q)) a (β k ω)
  let V k ω := s*(Nm k ω)
  let Z k := (S k).indicator (V k - T k)
  let I k := (S k).indicator (fun _ : Ω => (1:ℝ))
  have hq : q < 1 := exp_lt_one_iff.mpr (neg_neg_of_pos (mul_pos hs ha))
  have hp k ω : 0 ≤ T k ω := add_nonneg (div_nonneg hs.le (sub_nonneg.mpr hq.le))
    (div_nonneg (le_max_right ..) ha.le)
  have hmT k : StronglyMeasurable[𝓕 k] (T k) := by
    unfold T solveBudget; fun_prop (disch := first | apply hmβ)
  have hmV k : StronglyMeasurable[𝓕 (k+1)] (V k) := by
    unfold V; fun_prop (disch := first | apply hNm)
  have hmZ j : StronglyMeasurable[𝓕 j] (fun ω => ∑ k ∈ range j, Z k ω) := by
    apply Finset.stronglyMeasurable_fun_sum
    intro k hk
    have hkj := mem_range.mp hk
    exact (((hmV k).mono (𝓕.mono hkj)).sub ((hmT k).mono (𝓕.mono hkj.le))).indicator
      (𝓕.mono hkj.le _ (live k))
  have hmI j : StronglyMeasurable[𝓕 j] (fun ω => ∑ k ∈ range j, I k ω) := by
    apply Finset.stronglyMeasurable_fun_sum
    exact fun k hk => stronglyMeasurable_const.indicator (𝓕.mono (mem_range.mp hk).le _ (live k))
  have block := stopped_work_concentration μ 𝓕 𝓕.le Z I
    (fun k ω => by by_cases h : ω ∈ S k <;> simp [I,h]) hmZ hmI ha hu J hJ
  have hi k θ (hθ : 0 < θ) (hθa : θ < a) : Integrable (fun ω => exp (s*θ)^(Nm k ω)) μ := by
    have hm := (hNm k).mono (𝓕.le _) le_rfl
    apply (integrable_const (exp (s*θ)^n)).mono' (by fun_prop) (.of_forall fun ω => ?_)
    rw [Real.norm_of_nonneg (pow_nonneg (exp_pos _).le _)]
    exact pow_le_pow_right₀ (one_le_exp (mul_nonneg hs.le hθ.le)) (min_le_right ..)
  have step θ (hθ : 0 < θ) (hθa : θ < a) k :=
    conditional_work_mgf (𝓕.le k) ((hNm k).mono (𝓕.le _) le_rfl)
      (.of_forall (hb k)) ha hs hθ hθa (hi k θ hθ hθa)
      (truncated_conditional_tail (exp_pos _).le (.of_forall (hb k)) (htail k) n)
  specialize block (by
    intro θ hθ hθa k
    let ψ := θ^2/(2*a*(a-θ))
    let A ω := θ*T k ω + ψ
    have hA : StronglyMeasurable[𝓕 k] A := (stronglyMeasurable_const.mul (hmT k)).add_const _
    have hstep : ∀ᵐ ω ∂μ, (μ[fun v => exp (s*θ)^(Nm k v) | 𝓕 k]) ω ≤ exp (A ω) := by
      filter_upwards [step θ hθ hθa k] with ω h
      convert h using 2
      dsimp [A, T, ψ, q]
      rw [← cutoff_budget hs ha (β k ω)]; ring
    have h := normalize_active (𝓕.le k) (live k) hA (fun ω => add_nonneg (mul_nonneg hθ.le (hp k ω))
      (div_nonneg (sq_nonneg _) (by positivity))) (hi k θ hθ hθa) hstep
    have heq : (fun ω => exp (θ*Z k ω-ψ*I k ω)) =
        (S k).indicator (fun ω => exp (-A ω)*exp (s*θ)^(Nm k ω)) + (S k)ᶜ.indicator 1 := by
      ext ω; by_cases hx : k ≤ K ω
      · simp [A,Z,I,V,S,hx,← exp_nat_mul,← exp_add]; ring
      · simp [Z,I,S,hx]
    change Integrable (fun ω => exp (θ*Z k ω-ψ*I k ω)) μ ∧ μ[fun ω => exp (θ*Z k ω-ψ*I k ω) | 𝓕 k] ≤ᵐ[μ] 1
    rw [heq]; exact h)
  have H : ∀ᵐ ω ∂μ, Wn n ω - B ω ≤ ∑ k ∈ range J, Z k ω := by
    filter_upwards [hK, warm] with ω hk ⟨hr,hw⟩
    rw [sum_active K J (fun k => V k-T k) ω hk]
    change _ ≤ ∑ k ∈ range (K ω+1), (V k ω-T k ω)
    rw [sum_sub_distrib]
    exact sub_le_sub_left (sum_solveBudget (β := fun k => β k ω) (r := fun k => r k ω)
      (K ω) hf ha hD hr (fun k _ => hb (k+1) ω) (fun k hi => (hw k hi).1)
      (fun k hi => (hw k hi).2)) _
  have mono {A A' : Set Ω} (h : A ≤ᵐ[μ] A') : μ.real A ≤ μ.real A' :=
    ENNReal.toReal_mono (measure_ne_top μ A') (measure_mono_ae h)
  constructor
  · refine (mono ?_).trans block.1
    filter_upwards [H] with ω h hω
    exact (lt_sub_iff_add_lt'.mpr hω).trans_le h
  · refine (mono ?_).trans block.2
    filter_upwards [H,hK] with ω h hk hω
    change ((∑ k ∈ range J, I k ω)+4*u)/(2*a) < _
    have hc : (∑ k ∈ range J, I k ω) = (K ω : ℝ)+1 := by
      simpa [I,S] using sum_active K J (fun _ _ => (1:ℝ)) ω hk
    rw [hc]; exact (lt_sub_iff_add_lt'.mpr hω).trans_le h

end GeneralInexactness.Inner
