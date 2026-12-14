import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.MeasureTheory.Integral.DominatedConvergence
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Tactic

/-! Inner stopping. At one fixed outer history, μ is the law of the inner solve,
q = α^s, and n counts blocks of s iterations. -/
open MeasureTheory Finset Filter Topology
namespace GeneralInexactness.Inner

/-- Failure of both graph tests forces the error above the Markov threshold.
Here d is ‖y-w‖, e is the graph error norm, r is ‖R(w)‖, and t is γδ. -/
theorem failure_threshold {σ d e r t z : ℝ} (hσ : 0 < σ)
    (hr : r ≤ d + e) (hz : z ≤ e + d) (hrel : σ * d < e) (hterm : t < z) :
    σ / (1 + σ) * max r t < e := by
  rw [div_mul_eq_mul_div, div_lt_iff₀ (by linarith : 0 < 1 + σ)]
  have h : max r t ≤ d + e := max_le hr (by linarith)
  nlinarith [mul_le_mul_of_nonneg_left h hσ.le]

/-- The squared residual energy E is bounded in mean at a check.
S is the event that the run survives that check. -/
theorem stopping_tail {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] {E : Ω → ℝ} {S : Set Ω} {threshold B : ℝ}
    (ht : 0 < threshold) (hE : Integrable E μ) (hpos : 0 ≤ᵐ[μ] E)
    (hfail : ∀ ω ∈ S, threshold ≤ E ω) (hcontract : ∫ ω, E ω ∂μ ≤ B) :
    μ.real S ≤ min 1 (B / threshold) := by
  refine le_min measureReal_le_one ((le_div_iff₀ ht).2 ?_)
  have h := measureReal_mono (μ := μ) (show S ⊆ {ω | threshold ≤ E ω} from hfail)
  calc
    μ.real S * threshold ≤ threshold * μ.real {ω | threshold ≤ E ω} := by
      rw [mul_comm]; exact mul_le_mul_of_nonneg_left h ht.le
    _ ≤ _ := (mul_meas_ge_le_integral_of_nonneg hpos hE threshold).trans hcontract

/-- A geometric survival bound implies almost sure finite termination. -/
theorem terminates_ae {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {S : ℕ → Set Ω} {β q : ℝ} (hq : 0 < q) (hq' : q < 1)
    (h : ∀ n, μ.real (S n) ≤ β * q ^ n) : μ (⋂ n, S n) = 0 := by
  apply (measureReal_eq_zero_iff (by finiteness)).1
  refine le_antisymm ?_ measureReal_nonneg
  have ht := (tendsto_pow_atTop_nhds_zero_of_lt_one hq.le hq').const_mul β
  exact le_of_tendsto_of_tendsto' tendsto_const_nhds (by simpa using ht)
    fun n ↦ (measureReal_mono (Set.iInter_subset S n)).trans (h n)

noncomputable def cutoff (β q : ℝ) : ℝ := max (Real.log β) 0 / (-Real.log q)

theorem cutoff_nonneg {β q : ℝ} (hq : 0 < q) (hq' : q < 1) :
    0 ≤ cutoff β q :=
  div_nonneg (le_max_right ..) (neg_nonneg.2 (Real.log_nonpos hq.le hq'.le))

theorem shifted_tail {β q : ℝ} (hβ : 0 ≤ β) (hq : 0 < q) (hq' : q < 1) (n : ℕ) :
    β * q ^ n ≤ q ^ ((n : ℝ) - cutoff β q) := by
  rcases hβ.eq_or_lt with h | hb
  · simp [← h, Real.rpow_nonneg hq.le]
  have hlog := Real.log_neg hq hq'
  have hc : cutoff β q * (-Real.log q) = max (Real.log β) 0 :=
    div_mul_cancel₀ _ (neg_ne_zero.mpr hlog.ne)
  rw [← Real.rpow_natCast, Real.rpow_def_of_pos hq, Real.rpow_def_of_pos hq,
    ← Real.exp_log hb, ← Real.exp_add, Real.exp_le_exp, Real.exp_log hb]
  nlinarith [le_max_left (Real.log β) 0]

/-- The first check guaranteed by a deterministic geometric contraction. -/
theorem deterministic_stopping {β q : ℝ} (hβ : 0 ≤ β) (hq : 0 < q) (hq' : q < 1)
    {passes : ℕ → Prop} (h : ∀ j, β * q ^ j ≤ 1 → passes j) :
    ∃ j ≤ ⌈cutoff β q⌉₊, passes j := by
  refine ⟨_, le_rfl, h _ ((shifted_tail hβ hq hq' _).trans ?_)⟩
  exact Real.rpow_le_one hq.le hq'.le (sub_nonneg.2 (Nat.le_ceil _))

/-- Sharp tail-sum bound, including the fractional part of the check index. -/
theorem sum_stopping_tails {p : ℕ → ℝ} {β q : ℝ} (hβ : 0 ≤ β) (hq : 0 < q) (hq' : q < 1)
    (hp : ∀ n, 0 ≤ p n) (ht : ∀ n, p n ≤ min 1 (β * q ^ n)) :
    (∑' n, p n) ≤ cutoff β q + 1 / (1 - q) := by
  let l := cutoff β q
  let m := ⌈l⌉₊
  let d : ℝ := m - l
  have hd : 0 ≤ d := sub_nonneg.2 (Nat.le_ceil _)
  have hd' : d ≤ 1 := by
    have := Nat.ceil_lt_add_one (cutoff_nonneg (β := β) hq hq'); dsimp [d,m,l]; linarith
  have hg := summable_geometric_of_lt_one hq.le hq'
  have hs := Summable.of_nonneg_of_le hp (fun n ↦ (ht n).trans (min_le_right ..)) (hg.mul_left β)
  rw [← hs.sum_add_tsum_nat_add m]
  have hhead : ∑ n ∈ range m, p n ≤ (m : ℝ) := by
    simpa using Finset.sum_le_sum (s := range m) (fun n _ ↦ (ht n).trans (min_le_left ..))
  have htail : (∑' n, p (n + m)) ≤ q ^ d / (1 - q) := by
    calc
      _ ≤ ∑' n : ℕ, q ^ d * q ^ n := Summable.tsum_le_tsum (fun n ↦ by
        calc
          p (n + m) ≤ q ^ ((↑(n + m) : ℝ) - l) :=
            ((ht _).trans (min_le_right ..)).trans (shifted_tail hβ hq hq' _)
          _ = q ^ d * q ^ n := by
            rw [← Real.rpow_natCast q n, ← Real.rpow_add hq]
            congr 1; push_cast; dsimp [d]; ring)
        ((summable_nat_add_iff m).2 hs) (hg.mul_left _)
      _ = _ := by rw [tsum_mul_left, tsum_geometric_of_lt_one hq.le hq', div_eq_mul_inv]
  have hchord := (convexOn_rpow_left hq).2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ (1 : ℝ))
    (sub_nonneg.2 hd') hd (sub_add_cancel 1 d)
  simp only [smul_eq_mul, mul_zero, zero_add, mul_one, Real.rpow_zero, Real.rpow_one] at hchord
  have hc : q ^ d / (1-q) ≤ 1/(1-q) - d := by
    apply (div_le_iff₀ (by linarith : 0 < 1-q)).2
    rw [sub_mul, div_mul_cancel₀ _ (by linarith)]
    linarith
  change _ ≤ l + _
  dsimp [d] at hc
  linarith

/-- Discrete tail summation with nonnegative weights (also used for exponential moments). -/
theorem integral_tail_sum {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (N : Ω → ℕ) (hN : Measurable N) (v : ℕ → ℝ) (hv : ∀ j, 0 ≤ v j)
    (hs : Summable fun j ↦ v j * μ.real {ω | j < N ω}) :
    ∫ ω, ∑ j ∈ range (N ω), v j ∂μ = ∑' j, v j * μ.real {ω | j < N ω} := by
  classical
  let S (j : ℕ) := {ω | j < N ω}
  have hm (j : ℕ) : MeasurableSet (S j) := measurableSet_lt measurable_const hN
  let f (j : ℕ) := (S j).indicator (fun _ : Ω ↦ v j)
  have hi (j : ℕ) : Integrable (f j) μ := (integrable_const _).indicator (hm j)
  have hfi (j : ℕ) : ∫ ω, f j ω ∂μ = v j * μ.real (S j) := by
    dsimp only [f]
    rw [integral_indicator (hm j), setIntegral_const, smul_eq_mul, mul_comm]
  have hn (j : ℕ) (ω : Ω) : ‖f j ω‖ = f j ω := by
    simp only [f, Set.indicator_apply]; split <;> simp [Real.norm_of_nonneg (hv _)]
  have heq (ω : Ω) : (∑' j, f j ω) = ∑ j ∈ range (N ω), v j := by
    rw [tsum_eq_sum (s := range (N ω)) (fun j hj ↦ by
      simp [f,S, show ¬j < N ω from fun h ↦ hj (mem_range.mpr h)])]
    exact Finset.sum_congr rfl (fun j hj ↦ by simp [f,S,mem_range.mp hj])
  simpa only [heq,hfi] using
    (integral_tsum_of_summable_integral_norm hi (by simpa only [hn,hfi] using hs)).symm

/-- The first moment in block units, under any fixed inner probability law. -/
theorem expected_checks {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (N : Ω → ℕ) (hN : Measurable N) {β q : ℝ} (hβ : 0 ≤ β) (hq : 0 < q) (hq' : q < 1)
    (ht : ∀ j, μ.real {ω | j < N ω} ≤ min 1 (β * q ^ j)) :
    (∫ ω, (N ω : ℝ) ∂μ) ≤ cutoff β q + 1 / (1-q) := by
  have hs := Summable.of_nonneg_of_le (fun _ ↦ measureReal_nonneg)
    (fun j ↦ (ht j).trans (min_le_right ..)) ((summable_geometric_of_lt_one hq.le hq').mul_left β)
  have h := integral_tail_sum μ N hN (fun _ ↦ 1) (fun _ ↦ zero_le_one) (by simpa using hs)
  simp only [sum_const, card_range, nsmul_eq_mul, mul_one, one_mul] at h
  rw [h]
  exact sum_stopping_tails hβ hq hq' (fun _ ↦ measureReal_nonneg) ht

end GeneralInexactness.Inner
