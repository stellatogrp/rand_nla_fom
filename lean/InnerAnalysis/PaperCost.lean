import Paper.CostDefs
import InnerAnalysis.PaperWork
import InnerAnalysis.CheckFrequency

namespace Paper.InnerProof
open OuterConvergence GeneralInexactness.Inner MeasureTheory ProbabilityTheory Finset Real
noncomputable section
variable {H Ω : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [m : MeasurableSpace Ω]
  {μ : Measure Ω} [IsProbabilityMeasure μ] {F : Filtration ℕ m} {J : H → H} {p : InnerParams}
  {X : Ω → InnerPath H} {τ : ℝ}

theorem expected_cost_identity (hJ : Firm J) (fixed : (fixed J).Nonempty) (ht : 0 < τ)
    (hist : InnerHistory μ F X J p τ) (run : ∀ ω, (X ω).Follows J p.σ τ 1)
    (contract : ContractsConditionally μ F X p) {w₀ : H} (cold : ∀ ω, (X ω).w 0 = w₀)
    (init outer inner test : ℝ) :
    let k := ∫ ω, ((X ω).Kδ p.σ τ:ℝ) ∂μ
    let n := ∫ ω, (X ω).work p τ ∂μ
    (∫ ω, (X ω).cost p τ init outer inner test ∂μ) =
      init+outer*(k+1)+inner*n+test*(k+1+n/p.s) := by
  let K ω := (X ω).Kδ p.σ τ
  let W ω := (X ω).work p τ
  let b k ω := (p.s:ℝ)*((X ω).blocks p.σ τ k:ℝ)
  let cap := workCap J p.σ 1 τ w₀ + 1
  have hcap : ∀ᵐ ω ∂μ, K ω < cap := by
    filter_upwards [returns_ae hJ ht hist run contract] with ω h
    exact Nat.lt_succ_of_le (by simpa [cap,K,← cold ω] using
      (path_bounds hJ fixed ht zero_lt_one (admissible_one p) (run ω) h).1)
  have hKm : Measurable K := measurable_of_Ici (fun k => F.le k _ (hist.live k))
  have hKi : Integrable (fun ω => (K ω:ℝ)) μ := (integrable_const (cap:ℝ)).mono' (by fun_prop)
    (by filter_upwards [hcap] with ω h; simpa using (Nat.cast_le (α := ℝ)).mpr h.le)
  have hb k : Integrable (b k) μ := (checks_integrable hJ ht hist contract k (fun j ω => (run ω).graph k j)).const_mul _
  have hWi : Integrable W μ :=
    (integrable_finsetSum (range cap) (fun k _ => (hb k).indicator (F.le k _ (hist.live k)))).congr
      (hcap.mono (fun ω h => sum_active K cap b ω h))
  have hcount (ω : Ω) : W ω/p.s = ∑ k ∈ range (K ω+1), ((X ω).blocks p.σ τ k:ℝ) := by
    dsimp only [W,InnerPath.work]; rw [← mul_sum,mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr p.hs.ne')]
  have hh (ω : Ω) : (X ω).cost p τ init outer inner test =
      init+outer*((K ω:ℝ)+1)+inner*W ω+test*((K ω:ℝ)+1+W ω/p.s) := by
    rw [hcount]; dsimp [InnerPath.cost,W,InnerPath.work,K]
    simp only [sum_add_distrib,mul_add,mul_one,← mul_sum,sum_const,card_range,nsmul_eq_mul,
      Nat.cast_add,Nat.cast_one]; ring
  simp_rw [hh]
  have hi₁ : Integrable (fun ω => (K ω:ℝ)+1) μ := hKi.add (integrable_const _)
  have hi₂ : Integrable (fun ω => init+outer*((K ω:ℝ)+1)) μ :=
    (integrable_const _).add (hi₁.const_mul _)
  have hi₃ : Integrable (fun ω => init+outer*((K ω:ℝ)+1)+inner*W ω) μ :=
    hi₂.add (hWi.const_mul _)
  have hi₄ : Integrable (fun ω => (K ω:ℝ)+1+W ω/(p.s:ℝ)) μ := hi₁.add (hWi.div_const _)
  rw [integral_add hi₃ (hi₄.const_mul test), integral_add hi₂ (hWi.const_mul inner),
    integral_add (integrable_const init) (hi₁.const_mul outer)]
  simp only [integral_const_mul,integral_add hi₁ (hWi.div_const (p.s:ℝ)),integral_div,
    integral_add hKi (integrable_const (1:ℝ)),integral_const,probReal_univ,one_smul]
  rfl
end
end Paper.InnerProof
