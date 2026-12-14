import InnerAnalysis.Basic
import InnerAnalysis.GeometricMGF
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Integral.IntegralEqImproper

/-! Exponential moments of inner work and the stopped exponential process. -/
open Finset MeasureTheory
namespace GeneralInexactness.Inner

private theorem exp_tail_series {p : ℕ → ℝ} {a q β : ℝ} (ha : 1 < a) (hq : 0 < q)
    (haq : a*q < 1) (hβ : 0 ≤ β) (hp : ∀ n, 0 ≤ p n)
    (ht : ∀ n, p n ≤ min 1 (β*q^n)) :
    Summable (fun n ↦ a^n*p n) ∧ 1 + (a-1)*(∑' n, a^n*p n) ≤
      a ^ cutoff β q * (a*(1-q)/(1-a*q)) := by
  have ha' : 0 < a := by linarith
  have hq' : q < 1 := by nlinarith
  have hg := summable_geometric_of_lt_one (mul_nonneg ha'.le hq.le) haq
  have hs := Summable.of_nonneg_of_le (fun n ↦ mul_nonneg (pow_nonneg ha'.le n) (hp n))
    (fun n ↦ calc
      a^n*p n ≤ a^n*(β*q^n) := mul_le_mul_of_nonneg_left ((ht n).trans (min_le_right ..)) (by positivity)
      _ = β*(a*q)^n := by rw [mul_pow]; ring) (hg.mul_left β)
  refine ⟨hs, ?_⟩
  let l := cutoff β q
  let m := ⌈l⌉₊
  let d : ℝ := m-l
  let A := (a-1)/(1-a*q)
  have hA : 0 ≤ A := by dsimp [A]; positivity
  have hd : 0 ≤ d := sub_nonneg.2 (Nat.le_ceil _)
  have hd' : d ≤ 1 := by
    have := Nat.ceil_lt_add_one (cutoff_nonneg (β := β) hq hq'); dsimp [d,m,l]; linarith
  have hh : ∑ n ∈ range m, a^n*p n ≤ ∑ n ∈ range m, a^n := by
    apply Finset.sum_le_sum
    intro n _
    simpa using mul_le_mul_of_nonneg_left ((ht n).trans (min_le_left ..)) (pow_nonneg ha'.le n)
  have htail : (∑' n, a^(n+m)*p (n+m)) ≤ a^m*q^d/(1-a*q) := by
    calc
      _ ≤ ∑' n : ℕ, (a^m*q^d)*(a*q)^n := Summable.tsum_le_tsum (fun n ↦ by
        have h := ((ht (n+m)).trans (min_le_right ..)).trans (shifted_tail hβ hq hq' _)
        rw [show (↑(n+m):ℝ)-cutoff β q = d+(n:ℝ) by push_cast; dsimp [d,l]; ring,
          Real.rpow_add hq, Real.rpow_natCast] at h
        calc
          _ ≤ a^(n+m)*(q^d*q^n) := mul_le_mul_of_nonneg_left h (by positivity)
          _ = _ := by rw [pow_add,mul_pow]; ring)
        ((summable_nat_add_iff m).2 hs) (hg.mul_left _)
      _ = _ := by rw [tsum_mul_left, tsum_geometric_of_lt_one (by positivity) haq, div_eq_mul_inv]
  have hchord (b : ℝ) (hb : 0 < b) : b^d ≤ 1-d+d*b := by
    simpa using (convexOn_rpow_left hb).2 (Set.mem_univ (0:ℝ)) (Set.mem_univ (1:ℝ))
      (sub_nonneg.2 hd') hd (sub_add_cancel 1 d)
  have hsame : 1+A = a*(1-q)/(1-a*q) := by dsimp [A]; field_simp [show 1-a*q ≠ 0 by linarith]; ring
  have hbnd : a^d*(1+A*q^d) ≤ 1+A := by
    have hEnd : a+A*(a*q) = 1+A := by dsimp [A]; field_simp [show 1-a*q ≠ 0 by linarith]; ring
    have h := mul_le_mul_of_nonneg_left (hchord (a*q) (by positivity)) hA
    rw [Real.mul_rpow ha'.le hq.le] at h
    nlinarith [hchord a ha', congrArg (fun x ↦ x*d) hEnd]
  have hpow : a^m = a^l*a^d := by
    rw [← Real.rpow_add ha', show l+d = (m:ℝ) by dsimp [d]; ring, Real.rpow_natCast]
  calc
    _ ≤ a^m*(1+A*q^d) := by
      rw [← hs.sum_add_tsum_nat_add m]
      have := mul_le_mul_of_nonneg_left (add_le_add hh htail) (sub_nonneg.2 ha.le)
      have hgeo := mul_geom_sum a m
      dsimp [A]; linarith [show (a-1)*(a^m*q^d/(1-a*q)) = a^m*((a-1)/(1-a*q)*q^d) by ring]
    _ = a^l*(a^d*(1+A*q^d)) := by rw [hpow]; ring
    _ ≤ _ := by rw [← hsame]; exact mul_le_mul_of_nonneg_left hbnd (Real.rpow_nonneg ha'.le _)

/-- Conditional-law exponential moment at a single outer history. N counts checks. -/
theorem stopping_mgf {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (N : Ω → ℕ) (hN : Measurable N) {a q β : ℝ} (ha : 1 < a) (hq : 0 < q)
    (haq : a*q < 1) (hβ : 0 ≤ β) (ht : ∀ j, μ.real {ω | j < N ω} ≤ min 1 (β*q^j)) :
    Integrable (fun ω ↦ a^(N ω)) μ ∧
    (∫ ω, a^(N ω) ∂μ) ≤ a ^ cutoff β q * (a*(1-q)/(1-a*q)) := by
  let p (j : ℕ) := μ.real {ω | j < N ω}
  obtain ⟨hs,H⟩ := exp_tail_series ha hq haq hβ (fun _ ↦ measureReal_nonneg) ht
  let v : ℕ → ℝ := fun j ↦ match j with | 0 => 1 | n+1 => (a-1)*a^n
  have hv (j : ℕ) : 0 ≤ v j := by cases j <;> dsimp [v] <;> positivity
  have shift j : v (j+1)*μ.real {ω | j+1 < N ω+1} = (a-1)*(a^j*p j) := by
    simp [v,p,mul_assoc]
  have hvsum : Summable (fun j ↦ v j*μ.real {ω | j < N ω+1}) := by
    apply (summable_nat_add_iff 1).1
    simpa only [shift] using hs.mul_left (a-1)
  have hvN j : ∑ i ∈ range (j+1), v i = a^j := by
    rw [sum_range_succ']; change (∑ i ∈ range j, (a-1)*a^i)+1 = a^j
    rw [← Finset.mul_sum, mul_geom_sum]; ring
  have HE := integral_tail_sum μ (fun ω ↦ N ω+1) (hN.add_const 1) v hv hvsum
  simp_rw [hvN] at HE
  rw [← hvsum.sum_add_tsum_nat_add 1, Finset.sum_range_one] at HE
  simp only [shift,tsum_mul_left, Nat.zero_lt_succ, Set.setOf_true, probReal_univ, v,mul_one] at HE
  constructor
  · by_contra hn
    rw [integral_undef hn] at HE
    have hnon : 0 ≤ ∑' n, a^n*p n := tsum_nonneg fun n ↦ mul_nonneg (pow_nonneg (by linarith) _) measureReal_nonneg
    change (0:ℝ) = 1+(a-1)*(∑' n, a^n*p n) at HE
    nlinarith [mul_nonneg (sub_nonneg.2 ha.le) hnon]
  · exact HE.le.trans H

/-- The centered exponential bound per inner solve, in the original iteration units. -/
theorem centered_mgf {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (N : Ω → ℕ) (hN : Measurable N) {β rate s θ : ℝ} (hβ : 0 ≤ β) (hs : 0 < s)
    (hθ : 0 < θ) (hθ' : θ < rate)
    (ht : ∀ j, μ.real {ω | j < N ω} ≤ min 1 (β * Real.exp (-(s*rate)) ^ j)) :
    ∫ ω, Real.exp (θ*(s*(N ω)-s*cutoff β (Real.exp (-(s*rate))) -
      s/(1-Real.exp (-(s*rate))))) ∂μ ≤ Real.exp (θ^2/(2*rate*(rate-θ))) := by
  let a := Real.exp (s*θ)
  let q := Real.exp (-(s*rate))
  have ha : 1 < a := Real.one_lt_exp_iff.mpr (mul_pos hs hθ)
  have haq : a*q < 1 := by
    dsimp [a,q]; rw [← Real.exp_add,Real.exp_lt_one_iff]; nlinarith [mul_pos hs (sub_pos.mpr hθ')]
  have H := (stopping_mgf μ N hN ha (Real.exp_pos _) haq hβ ht).2
  have G := InnerAnalysis.geometric_centered_mgf (hθ.trans hθ') hs hθ.le hθ'
  let c := θ*(s*cutoff β q+s/(1-q))
  have ident (ω : Ω) : Real.exp (θ*(s*(N ω)-s*cutoff β q - s/(1-q))) =
      a^(N ω)*Real.exp (-c) := by
    dsimp [a,c]; rw [← Real.exp_nat_mul, ← Real.exp_add]; congr 1; ring
  change ∫ ω, Real.exp (θ*(s*(N ω)-s*cutoff β q - s/(1-q))) ∂μ ≤ _
  simp_rw [ident]; rw [integral_mul_const]
  have HA : a ^ cutoff β q = Real.exp ((s*θ)*cutoff β q) := by
    rw [Real.rpow_def_of_pos (by dsimp [a]; positivity)]; simp [a]
  have HG : a*(1-q)/(1-a*q) ≤ Real.exp (s*θ/(1-q)+θ^2/(2*rate*(rate-θ))) := by
    simpa only [a,q,mul_comm] using G
  calc
    _ ≤ (a^cutoff β q * Real.exp (s*θ/(1-q)+θ^2/(2*rate*(rate-θ)))) * Real.exp (-c) :=
      mul_le_mul_of_nonneg_right (H.trans (mul_le_mul_of_nonneg_left HG (Real.rpow_nonneg (by linarith) _)))
        (Real.exp_pos _).le
    _ = _ := by rw [HA, ← Real.exp_add, ← Real.exp_add]; congr 1; dsimp [c]; ring

/-- Pull out the current wealth. Localization supplies integrability of the product. -/
private theorem predictable_product {Ω : Type*} [m : MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] {F : MeasurableSpace Ω} (hF : F ≤ m) {M Y : Ω → ℝ}
    (hFmeas : StronglyMeasurable[F] M) (hM : Integrable M μ) (hY : Integrable Y μ)
    (hM₀ : ∀ ω, 0 ≤ M ω) (hY₀ : ∀ ω, 0 ≤ Y ω) (hstep : (μ[Y | F]) ≤ᵐ[μ] 1) :
    Integrable (M*Y) μ ∧ (∫ ω, (M*Y) ω ∂μ) ≤ ∫ ω, M ω ∂μ := by
  classical
  letI : MeasurableSpace Ω := m
  let S (n : ℕ) := {ω | M ω ≤ n}
  have hs (n : ℕ) : MeasurableSet[F] (S n) := measurableSet_le hFmeas.measurable measurable_const
  have ht n := hF _ (hs n)
  have cover : @AECover Ω ℕ m μ Filter.atTop S :=
    ⟨ae_of_all _ (fun ω ↦ Filter.eventually_atTop.2 ⟨⌈M ω⌉₊, fun n hn ↦
      (Nat.le_ceil _).trans (Nat.cast_le.mpr hn)⟩), ht⟩
  have truncated (n : ℕ) : Integrable ((S n).indicator M * Y) μ := by
    apply (hY.const_mul (n:ℝ)).mono' (((hM.indicator (ht n)).1).mul hY.1)
    filter_upwards with ω
    simp only [Pi.mul_apply, Set.indicator_apply]
    split
    · rename_i h
      rw [Real.norm_of_nonneg (mul_nonneg (hM₀ _) (hY₀ _))]
      exact mul_le_mul_of_nonneg_right h (hY₀ ω)
    · simp only [zero_mul,norm_zero]; exact mul_nonneg (Nat.cast_nonneg _) (hY₀ ω)
  have hp (n : ℕ) : (S n).indicator (M*Y) = (S n).indicator M * Y := by
    ext ω; simp only [Set.indicator_apply, Pi.mul_apply]; split <;> simp
  have hloc : Integrable (M*Y) μ := by
    apply cover.integrable_of_integral_norm_bounded (∫ ω, M ω ∂μ) (fun n ↦
      (integrable_indicator_iff (ht n)).1 ((hp n) ▸ truncated n))
    filter_upwards with n
    simp_rw [show ∀ ω, ‖(M*Y) ω‖ = (M*Y) ω from fun ω ↦ Real.norm_of_nonneg (mul_nonneg (hM₀ _) (hY₀ _))]
    rw [← integral_indicator (ht n), hp, ← integral_condExp hF]
    apply integral_mono_ae integrable_condExp hM
    filter_upwards [condExp_mul_of_stronglyMeasurable_left (hFmeas.indicator (hs n)) (truncated n) hY,
      hstep] with ω he hy
    rw [he]; simp only [Pi.mul_apply,Set.indicator_apply]
    split
    · simpa using mul_le_mul_of_nonneg_left hy (hM₀ ω)
    · simpa using hM₀ ω
  refine ⟨hloc, ?_⟩
  rw [← integral_condExp hF (f := M*Y)]
  apply integral_mono_ae integrable_condExp hM
  filter_upwards [condExp_mul_of_stronglyMeasurable_left hFmeas hloc hY,hstep] with ω he hy
  rw [he]; simpa using mul_le_mul_of_nonneg_left hy (hM₀ ω)

/-- The product of predictable wealth and normalized nonnegative increments stays
below its initial mean. Stopped increments are one. -/
theorem product_mean {Ω : Type*} [m : MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (F : ℕ → MeasurableSpace Ω) (hF : ∀ k, F k ≤ m) (M Y : ℕ → Ω → ℝ)
    (h₀ : M 0 = 1) (hupdate : ∀ k, M (k+1) = M k * Y k)
    (hmeas : ∀ k, StronglyMeasurable[F k] (M k)) (hpos : ∀ k ω, 0 ≤ M k ω)
    (hY : ∀ k, Integrable (Y k) μ) (hY₀ : ∀ k ω, 0 ≤ Y k ω)
    (hstep : ∀ k, (μ[Y k | F k]) ≤ᵐ[μ] 1) (j : ℕ) :
    Integrable (M j) μ ∧ (∫ ω, M j ω ∂μ) ≤ 1 := by
  induction j with
  | zero => rw [h₀]; exact ⟨integrable_const 1, by simp⟩
  | succ k ih =>
    rw [hupdate]
    obtain ⟨hi,hb⟩ := predictable_product μ (hF k) (hmeas k) ih.1 (hY k) (hpos k) (hY₀ k) (hstep k)
    exact ⟨hi,hb.trans ih.2⟩

/-- Markov bound for a compensated exponential, with a random count C. -/
theorem compensated_tail {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (X C : Ω → ℝ) {θ ψ u : ℝ} (hθ : 0 < θ)
    (hi : Integrable (fun ω ↦ Real.exp (θ*X ω-ψ*C ω)) μ)
    (hm : ∫ ω, Real.exp (θ*X ω-ψ*C ω) ∂μ ≤ 1) :
    μ.real {ω | (ψ*C ω+u)/θ < X ω} ≤ Real.exp (-u) := by
  have H := stopping_tail μ (Real.exp_pos u) hi
    (Filter.Eventually.of_forall fun ω ↦ (Real.exp_pos _).le)
    (S := {ω | (ψ*C ω+u)/θ < X ω}) (fun ω h ↦ by
      apply Real.exp_le_exp.2
      have h' := (div_lt_iff₀ hθ).1 h; linarith) hm
  simpa [Real.exp_neg] using H.trans (min_le_right ..)

/-- The fixed-horizon Bernstein threshold and the realized-count threshold. Here
u = log(1/η), J is the bound on the number of solves, and X is the centered work. -/
theorem work_concentration {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (X C : Ω → ℝ) {rate u J : ℝ} (hr : 0 < rate) (hu : 0 < u) (hJ : 0 < J)
    (hC : ∀ ω, C ω ≤ J)
    (h : ∀ θ, 0 < θ → θ < rate →
      Integrable (fun ω ↦ Real.exp (θ*X ω-θ^2/(2*rate*(rate-θ))*C ω)) μ ∧
      ∫ ω, Real.exp (θ*X ω-θ^2/(2*rate*(rate-θ))*C ω) ∂μ ≤ 1) :
    μ.real {ω | (Real.sqrt (2*J*u)+u)/rate < X ω} ≤ Real.exp (-u) ∧
    μ.real {ω | (C ω+4*u)/(2*rate) < X ω} ≤ Real.exp (-u) := by
  have bound θ (ht : 0 < θ) (ht' : θ < rate) :=
    compensated_tail μ X C (u := u) ht (h θ ht ht').1 (h θ ht ht').2
  constructor
  · let A := Real.sqrt J
    let B := Real.sqrt (2*u)
    have ha : 0 < A := Real.sqrt_pos.2 hJ
    have hb : 0 < B := Real.sqrt_pos.2 (by positivity)
    let θ := rate*B/(A+B)
    have ht : 0 < θ := by dsimp [θ]; positivity
    have ht' : θ < rate := (div_lt_iff₀ (by positivity : 0 < A+B)).2 (by nlinarith [mul_pos hr ha])
    apply le_trans (measureReal_mono (s₂ := {ω | (θ^2/(2*rate*(rate-θ))*C ω+u)/θ < X ω}) ?_) (bound θ ht ht')
    intro ω hω
    have hid : (θ^2/(2*rate*(rate-θ))*J+u)/θ = (Real.sqrt (2*J*u)+u)/rate := by
      have hsq : Real.sqrt (2*J*u) = A*B := by
        rw [show 2*J*u=J*(2*u) by ring, Real.sqrt_mul hJ.le]
      rw [hsq]
      have ha2 : A^2=J := Real.sq_sqrt hJ.le
      have hb2 : B^2=2*u := Real.sq_sqrt (by positivity)
      have hrθ : rate-θ=rate*A/(A+B) := by dsimp [θ]; field_simp; ring
      rw [hrθ, ← ha2, show u=B^2/2 by linarith]; dsimp [θ]; field_simp; ring
    simp only [Set.mem_setOf_eq] at hω ⊢
    apply lt_of_le_of_lt _ hω
    rw [← hid]
    gcongr
    exact hC ω
  · have ht : 0 < rate/2 := by positivity
    have H := bound (rate/2) ht (by linarith)
    have hid (ω : Ω) : ((rate/2)^2/(2*rate*(rate-rate/2))*C ω+u)/(rate/2) =
        (C ω+4*u)/(2*rate) := by field_simp; ring
    simpa only [hid] using H

/-- Bernstein bounds from conditional exponential moments of stopped increments.
Z is the centered work on an active solve and zero afterwards. I is its activity
indicator; the partial sums of Z and I are known at the next outer history. -/
theorem stopped_work_concentration {Ω : Type*} [m : MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (F : ℕ → MeasurableSpace Ω) (hF : ∀ k, F k ≤ m)
    (Z I : ℕ → Ω → ℝ) (hI : ∀ k ω, I k ω ≤ 1)
    (predZ : ∀ j, StronglyMeasurable[F j] (fun ω ↦ ∑ k ∈ range j, Z k ω))
    (predI : ∀ j, StronglyMeasurable[F j] (fun ω ↦ ∑ k ∈ range j, I k ω))
    {rate u : ℝ} (hr : 0 < rate) (hu : 0 < u) (J : ℕ) (hJ : 0 < J)
    (hstep : ∀ θ, 0 < θ → θ < rate → ∀ k,
      let Y := fun ω ↦ Real.exp (θ*Z k ω-θ^2/(2*rate*(rate-θ))*I k ω)
      Integrable Y μ ∧ (μ[Y | F k]) ≤ᵐ[μ] 1) :
    μ.real {ω | (Real.sqrt (2*J*u)+u)/rate < ∑ k ∈ range J, Z k ω} ≤ Real.exp (-u) ∧
    μ.real {ω | ((∑ k ∈ range J, I k ω)+4*u)/(2*rate) < ∑ k ∈ range J, Z k ω} ≤ Real.exp (-u) := by
  apply work_concentration μ (fun ω ↦ ∑ k ∈ range J, Z k ω) (fun ω ↦ ∑ k ∈ range J, I k ω)
    hr hu (Nat.cast_pos.mpr hJ) (fun ω ↦ by simpa using Finset.sum_le_sum (s := range J) (fun k _ ↦ hI k ω))
  intro θ ht ht'
  let ψ := θ^2/(2*rate*(rate-θ))
  let M j ω := Real.exp (θ*(∑ k ∈ range j, Z k ω)-ψ*(∑ k ∈ range j, I k ω))
  let Y k ω := Real.exp (θ*Z k ω-ψ*I k ω)
  apply product_mean μ F hF M Y (by ext; simp [M]) (fun j ↦ ?_) (fun j ↦ ?_)
    (fun j ω ↦ (Real.exp_pos _).le) (fun k ↦ (hstep θ ht ht' k).1)
    (fun k ω ↦ (Real.exp_pos _).le) (fun k ↦ (hstep θ ht ht' k).2) J
  · ext ω; simp only [M,Y,sum_range_succ,Pi.mul_apply,← Real.exp_add]; congr 1; ring
  · exact Real.continuous_exp.comp_stronglyMeasurable
      ((stronglyMeasurable_const.mul (predZ j)).sub (stronglyMeasurable_const.mul (predI j)))

end GeneralInexactness.Inner
