import InnerAnalysis.Accounting
import InnerAnalysis.Conditional
import InnerAnalysis.GraphStopping

/-! Expected work over the random number of outer updates, including the terminal solve. -/
open MeasureTheory ProbabilityTheory Finset Filter
namespace GeneralInexactness.Inner

/-- Work in inner iterations, with each check block costing `s` iterations. -/
theorem conditional_stride_work {Ω : Type*} {F : MeasurableSpace Ω} [m : MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] (hm : F ≤ m) {N : Ω → ℕ}
    (hmN : Measurable[m] N) (hi : Integrable (fun ω => (N ω : ℝ)) μ) {β : Ω → ℝ}
    (hb : ∀ᵐ ω ∂μ, 0 ≤ β ω) {α : ℝ} (ha : 0 < α) (ha' : α < 1) {s : ℕ} (hs : 0 < s)
    (ht : ∀ j : ℕ, ∀ᵐ ω ∂μ, (μ⟦{v | j < N v} | F⟧) ω ≤ min 1 (β ω*(α^s)^j)) :
    ∀ᵐ ω ∂μ, (μ[fun v => (s : ℝ)*(N v : ℝ) | F]) ω ≤
      solveBudget (s/(1-α^s)) (Real.log (1/α)) (β ω) := by
  have H := conditional_checks hm hmN hi hb (pow_pos ha s) (pow_lt_one₀ ha.le ha' hs.ne') ht
  have he := condExp_smul (μ := μ) (s : ℝ) (fun v => (N v : ℝ)) F
  filter_upwards [H, he] with ω h he
  rw [show (μ[fun v => (s : ℝ)*(N v : ℝ) | F]) ω = s * (μ[fun v => (N v : ℝ) | F]) ω from he]
  refine (mul_le_mul_of_nonneg_left h (Nat.cast_nonneg _)).trans_eq ?_
  rw [cutoff_stride]
  unfold solveBudget
  have hi : (s : ℝ) ≠ 0 := by exact_mod_cast hs.ne'
  field_simp; ring

/-- Truncation recovers integrability as well as the bound for the actual work. -/
private theorem integral_of_truncations {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {U : ℕ → Ω → ℝ} {V : Ω → ℝ} {b : ℝ}
    (hm : AEStronglyMeasurable V μ) (hi : ∀ n, Integrable (U n) μ)
    (hz : ∀ n ω, 0 ≤ U n ω) (hmono : Monotone U) (hb : ∀ n, ∫ ω, U n ω ∂μ ≤ b)
    (hu : ∀ n ω, U n ω ≤ V ω) (he : ∀ ω, ∃ n, V ω = U n ω) :
    Integrable V μ ∧ (∫ ω, V ω ∂μ) ≤ b := by
  have hV : 0 ≤ᵐ[μ] V := .of_forall fun ω => (hz 0 ω).trans (hu 0 ω)
  have H : (∫⁻ ω, ENNReal.ofReal (V ω) ∂μ) ≤ ENNReal.ofReal b := by
    have heq ω : ENNReal.ofReal (V ω) = ⨆ n, ENNReal.ofReal (U n ω) := by
      obtain ⟨n, hn⟩ := he ω
      exact le_antisymm (hn ▸ le_iSup (fun j => ENNReal.ofReal (U j ω)) n) (iSup_le fun j => ENNReal.ofReal_le_ofReal (hu j ω))
    simp_rw [heq]
    rw [lintegral_iSup' (fun n => (hi n).aemeasurable.ennreal_ofReal)
      (.of_forall fun ω _ _ h => ENNReal.ofReal_le_ofReal (hmono h ω))]
    apply iSup_le
    intro n
    rw [← ofReal_integral_eq_lintegral_ofReal (hi n) (.of_forall (hz n))]
    exact ENNReal.ofReal_le_ofReal (hb n)
  have hInt : Integrable V μ := ⟨hm, (hasFiniteIntegral_iff_ofReal hV).2
    (lt_of_le_of_lt H ENNReal.ofReal_lt_top)⟩
  rw [← ofReal_integral_eq_lintegral_ofReal hInt hV] at H
  exact ⟨hInt, (ENNReal.ofReal_le_ofReal_iff ((integral_nonneg (hz 0)).trans (hb 0))).1 H⟩

/-- The cold initialization is deterministic. The histories reveal survival before the
next solve; the clipped squared residual estimates are needed only along the live run. -/
theorem expected_total_work {Ω : Type*} [m : MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] (F : ℕ → MeasurableSpace Ω) (hF : ∀ k, F k ≤ m)
    (K : Ω → ℕ) (hK : Measurable K) {J : ℕ} (cap : ∀ᵐ ω ∂μ, K ω < J)
    (active : ∀ k, MeasurableSet[F k] {ω | k ≤ K ω})
    (N : ℕ → Ω → ℕ) (meas : ∀ k, Measurable (N k))
    (β r : ℕ → Ω → ℝ) {α D floor cold initial : ℝ} {s : ℕ} (hs : 0 < s)
    (ha : 0 < α) (ha' : α < 1) (hf : 0 < floor) (hD : 1 ≤ D)
    (tail : ∀ k j : ℕ, ∀ᵐ ω ∂μ, (μ⟦{v | j < N k v} | F k⟧) ω ≤ min 1 (β k ω*(α^s)^j))
    (hb : ∀ᵐ ω ∂μ, ∀ k, 0 ≤ β k ω)
    (hwarm : ∀ᵐ ω ∂μ, β 0 ω = cold ∧ r 0 ω = initial ∧
      (∀ k ≤ K ω, floor ≤ r k ω) ∧
      ∀ k < K ω, β (k+1) ω*r (k+1) ω ≤ D*r k ω ∧ r (k+1) ω ≤ D*r k ω) :
    Integrable (fun ω => ∑ k ∈ range (K ω+1), (s : ℝ)*(N k ω : ℝ)) μ ∧
    (∫ ω, ∑ k ∈ range (K ω+1), (s : ℝ)*(N k ω : ℝ) ∂μ) ≤
      workBudget (s/(1-α^s)) (Real.log (1/α)) D cold initial floor (∫ ω, (K ω : ℝ) ∂μ) := by
  let c := (s : ℝ)/(1-α^s)
  let a := Real.log (1/α)
  let A k : Set Ω := {ω | k ≤ K ω}
  let W k ω := (s : ℝ)*(N k ω : ℝ)
  let V ω := ∑ k ∈ range J, (A k).indicator (W k) ω
  let Wm n k ω := (s : ℝ)*(min (N k ω) n : ℕ)
  let U n ω := ∑ k ∈ range J, (A k).indicator (Wm n k) ω
  let B (v : ℝ) := workBudget c a D cold initial floor v
  have hKi : Integrable (fun ω => (K ω : ℝ)) μ := (integrable_const (J : ℝ)).mono'
    (by fun_prop) (by filter_upwards [cap] with ω h; simpa using (Nat.cast_le (α := ℝ)).mpr h.le)
  have hB : Integrable (fun ω => B (K ω)) μ :=
    ((integrable_const _).add (hKi.mul_const _)).add (integrable_const _)
  have am k : MeasurableSet (A k) := hF k _ (active k)
  have hn (n k : ℕ) : Integrable (fun ω => ((min (N k ω) n : ℕ) : ℝ)) μ :=
    (integrable_const (n : ℝ)).mono' (by fun_prop) (by
      apply ae_of_all
      intro ω
      rw [Real.norm_of_nonneg (by positivity)]
      exact_mod_cast min_le_right (N k ω) n)
  have hU n : Integrable (U n) μ :=
    integrable_finsetSum _ fun k _ => ((hn n k).const_mul (s : ℝ)).indicator (am k)
  have bound n : (∫ ω, U n ω ∂μ) ≤ ∫ ω, B (K ω) ∂μ := by
    let T k := μ[Wm n k | F k]
    have hT : ∀ᵐ ω ∂μ, ∀ k, T k ω ≤ solveBudget c a (β k ω) := by
      apply ae_all_iff.mpr
      intro k
      apply conditional_stride_work (N := fun ω => min (N k ω) n) (hF k)
        ((meas k).min measurable_const) (hn n k) (hb.mono fun _ h => h k) ha ha' hs
      exact truncated_conditional_tail (pow_nonneg ha.le s) (hb.mono fun _ h => h k) (tail k) n
    apply expected_total μ F hF A active (Wm n) T (fun k => (hn n k).const_mul _)
      (fun _ => integrable_condExp) (fun _ => .of_forall fun _ _ => le_rfl) J hB
    filter_upwards [cap, hT, hwarm, hb] with ω hJ hT' ⟨h₀,hr₀,hr,hd⟩ hb'
    rw [sum_active K J T ω hJ]
    refine (sum_le_sum fun k _ => hT' k).trans ?_
    dsimp only [B]
    rw [← h₀, ← hr₀]
    apply sum_solveBudget (K ω) hf (Real.log_pos ((one_lt_div ha).2 ha')) hD hr
      (fun k _ => hb' (k+1)) (fun k hk => (hd k hk).1) (fun k hk => (hd k hk).2)
  have hVm : AEStronglyMeasurable V μ := (Finset.measurable_sum _ fun k _ =>
    (show Measurable (W k) by dsimp [W]; fun_prop).indicator (am k)).aestronglyMeasurable
  have hv := integral_of_truncations hVm hU (fun n ω => sum_nonneg fun k _ =>
    Set.indicator_nonneg (fun _ _ => by dsimp [Wm]; positivity) ω)
    (fun n l h ω => sum_le_sum fun k _ => Set.indicator_le_indicator
      (by dsimp [Wm]; gcongr)) bound
    (fun n ω => sum_le_sum fun k _ => Set.indicator_le_indicator
      (by dsimp [Wm, W]; gcongr; exact min_le_left ..)) (by
        intro ω
        refine ⟨(range J).sup fun k => N k ω, sum_congr rfl fun k hk => ?_⟩
        by_cases ha : ω ∈ A k
        · simp only [Set.indicator_of_mem ha, W, Wm, min_eq_left (Finset.le_sup (f := fun i => N i ω) hk)]
        · simp [ha])
  have heq := cap.mono fun ω hJ => sum_active K J W ω hJ
  refine ⟨hv.1.congr heq, ?_⟩
  rw [← integral_congr_ae heq]
  refine hv.2.trans_eq ?_
  dsimp only [B, workBudget]
  rw [integral_add (f := fun ω => solveBudget c a cold + (K ω : ℝ)*(c+Real.log D/a))
    (g := fun _ => Real.log (initial/floor)/a) ((integrable_const _).add (hKi.mul_const _)) (integrable_const _),
    integral_add (integrable_const _) (hKi.mul_const _), integral_mul_const]
  simp [c, a]

end GeneralInexactness.Inner
