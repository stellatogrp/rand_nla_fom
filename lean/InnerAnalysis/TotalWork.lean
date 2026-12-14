import InnerAnalysis.Basic
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic

/-! Amortization of warm starts and expected work up to a bounded outer stopping time. -/
open Finset MeasureTheory
namespace GeneralInexactness.Inner

/-- The warm-start corollary in squared units. A is (1+σ)² C₀/σ². -/
theorem warm_beta {A G e prev next : ℝ} (hA : 0 ≤ A) (hn : 0 < next)
    (h : e ≤ G * prev) : A * e / next ≤ (A * G) * prev / next := by
  apply div_le_div_of_nonneg_right _ hn.le
  simpa [mul_assoc] using mul_le_mul_of_nonneg_left h hA

/-- r is the squared residual clipped below by the squared terminal tolerance. -/
theorem telescope_beta {β r : ℕ → ℝ} {D floor : ℝ} (hfloor : 0 < floor)
    (hr : ∀ k, floor ≤ r k) (hD : 0 < D) (hb : ∀ k, 0 ≤ β (k+1))
    (hβ : ∀ k, β (k+1)*r (k+1) ≤ D*r k) (hdrift : ∀ k, r (k+1) ≤ D*r k) (K : ℕ) :
    ∑ k ∈ range K, max (Real.log (β (k+1))) 0 ≤
      K * Real.log D + Real.log (r 0 / floor) := by
  have hp k := hfloor.trans_le (hr k)
  have step k : max (Real.log (β (k+1))) 0 ≤ Real.log D + Real.log (r k) - Real.log (r (k+1)) := by
    rw [← Real.log_mul hD.ne' (hp k).ne', ← Real.log_div (mul_pos hD (hp k)).ne' (hp _).ne']
    have hz := Real.log_nonneg (show 1 ≤ D*r k/r (k+1) by
      rw [le_div_iff₀ (hp _)]; simpa using hdrift k)
    refine max_le ?_ hz
    rcases (hb k).eq_or_lt with he | he
    · simpa [← he] using hz
    · exact Real.log_le_log he ((le_div_iff₀ (hp _)).2 (hβ k))
  have H (j : ℕ) : ∑ k ∈ range j, max (Real.log (β (k+1))) 0 ≤
      j * Real.log D + Real.log (r 0) - Real.log (r j) := by
    induction j with
    | zero => simp
    | succ j ih => rw [sum_range_succ]; push_cast; linarith [step j]
  rw [Real.log_div (hp _).ne' hfloor.ne']
  linarith [H K, Real.log_le_log hfloor (hr K)]

/-- Deterministic total work: cold is the initial check's ceiling bound. -/
theorem total_work {N β r : ℕ → ℝ} {D floor rate c cold : ℝ}
    (hf : 0 < floor) (hr : ∀ k, floor ≤ r k) (hD : 0 < D) (hb : ∀ k, 0 ≤ β (k+1))
    (hβ : ∀ k, β (k+1)*r (k+1) ≤ D*r k) (hdrift : ∀ k, r (k+1) ≤ D*r k)
    (hl : 0 < rate) (h₀ : N 0 ≤ cold)
    (hN : ∀ k, N (k+1) ≤ c + max (Real.log (β (k+1))) 0 / rate) (K : ℕ) :
    ∑ k ∈ range (K+1), N k ≤ cold + K*(c+Real.log D/rate) + Real.log (r 0/floor)/rate := by
  rw [Finset.sum_range_succ' N]
  have H := Finset.sum_le_sum (s := range K) (fun k _ ↦ hN k)
  simp only [Finset.sum_add_distrib, sum_const, card_range, nsmul_eq_mul, ← Finset.sum_div] at H
  have H' := div_le_div_of_nonneg_right (telescope_beta hf hr hD hb hβ hdrift K) hl.le
  linarith [show ((K:ℝ)*Real.log D+Real.log (r 0/floor))/rate =
    K*(Real.log D/rate)+Real.log (r 0/floor)/rate by ring]

/-- Predictable survival events permit summing conditional work bounds, even
when the number of outer updates and the work of each solve are dependent. -/
theorem expected_total {Ω : Type*} [m : MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (F : ℕ → MeasurableSpace Ω) (hF : ∀ k, F k ≤ m) (active : ℕ → Set Ω)
    (ha : ∀ k, MeasurableSet[F k] (active k)) (W T : ℕ → Ω → ℝ)
    (hW : ∀ k, Integrable (W k) μ) (hT : ∀ k, Integrable (T k) μ)
    (hstep : ∀ k, ∀ᵐ ω ∂μ, ω ∈ active k → (μ[W k | F k]) ω ≤ T k ω)
    (J : ℕ) {B : Ω → ℝ} (hB : Integrable B μ)
    (hbudget : ∀ᵐ ω ∂μ, ∑ k ∈ range J, (active k).indicator (T k) ω ≤ B ω) :
    ∫ ω, ∑ k ∈ range J, (active k).indicator (W k) ω ∂μ ≤ ∫ ω, B ω ∂μ := by
  have hm k := hF k _ (ha k)
  calc
    _ = ∑ k ∈ range J, ∫ ω in active k, W k ω ∂μ := by
      rw [integral_finsetSum _ (fun k _ ↦ (hW k).indicator (hm k))]
      simp_rw [integral_indicator (hm _)]
    _ ≤ ∑ k ∈ range J, ∫ ω in active k, T k ω ∂μ := by
      apply Finset.sum_le_sum
      intro k _
      rw [← setIntegral_condExp (hF k) (hW k) (ha k)]
      exact setIntegral_mono_on_ae integrable_condExp.integrableOn (hT k).integrableOn (hm k) (hstep k)
    _ = ∫ ω, ∑ k ∈ range J, (active k).indicator (T k) ω ∂μ := by
      rw [integral_finsetSum _ (fun k _ ↦ (hT k).indicator (hm k))]
      simp_rw [integral_indicator (hm _)]
    _ ≤ _ := integral_mono_ae (integrable_finsetSum _ (fun k _ ↦ (hT k).indicator (hm k))) hB hbudget

end GeneralInexactness.Inner
