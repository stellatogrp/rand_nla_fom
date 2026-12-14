import Paper.Defs

/-! Statements for coauthor review, in manuscript order. -/

/-! ## The Degenerate Preconditioned Proximal Point Method -/

namespace Paper
section OuterPublic

open scoped InnerProductSpace Topology
open Finset Filter

variable {D H : Type*} [NormedAddCommGroup D] [InnerProductSpace ℝ D] [CompleteSpace D]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]

/-- `lem:B-properties`. The zeros of the reduced graph are the adjoint images of
the original zeros. Its resolvent admits the stated graph decomposition everywhere,
and the reduced graph is maximal monotone. -/
theorem reduced_operator_properties (C : D →L[ℝ] H) (A : H → Set H) {γ : ℝ} (hγ : 0 < γ)
    (hm : MaximalMonotone A) (_hzero : (zeros A).Nonempty) (hs : Function.Surjective C.adjoint)
    (hdom : ∀ t, ∃ v, γ⁻¹ • C (C.adjoint (t-v)) ∈ A v) :
    let B := reducedOperator C A
    zeros B = C.adjoint '' zeros A ∧
    (∀ x w, resolvent B γ x = w ↔
      ∃ v z, x = C.adjoint v+γ • z ∧ C z ∈ A v ∧ w = C.adjoint v) ∧
    (∀ x, ∃ v z, x = C.adjoint v+γ • z ∧ C z ∈ A v) ∧ MaximalMonotone B := by
  sorry

/-- `prop:certificate`. A terminal graph pair certifies both the original inclusion
and the fixed-point residual, independently of the relative test. -/
theorem terminal_certificate (C : D →L[ℝ] H) (A : H → Set H) {γ δ : ℝ} (hγ : 0 < γ)
    (hm : MaximalMonotone (reducedOperator C A)) (u : H) (z : D) (hz : C z ∈ A u)
    (hstop : ‖z‖ ≤ δ) :
    C z ∈ A u ∧ Metric.infDist 0 (A u) ≤ ‖C z‖ ∧ ‖C z‖ ≤ ‖C‖*δ ∧
      ‖C.adjoint u-resolvent (reducedOperator C A) γ (C.adjoint u)‖ ≤ γ*δ := by
  sorry

/-! ## Outer Convergence Guarantees -/

/-- `lem:exact-inexact-graph-pair-inequalities`. Firmness of J and R, the two graph
identities, the component bound, the four relative bounds, and the distance estimate. -/
theorem exact_inexact_graph_bounds (B : D → Set D) (hm : MaximalMonotone B)
    (hS : (zeros B).Nonempty) {σ γ : ℝ} (hσ : 0 ≤ σ) (hs : σ < 1) (hγ : 0 < γ) :
    let J := resolvent B γ
    let R := fun w => w-J w
    FirmlyNonexpansive J ∧ FirmlyNonexpansive R ∧
    (∀ w y z, z ∈ B y →
      J (γ • z+y) = y ∧ R (γ • z+y) = γ • z ∧
      ‖y-J w‖^2+‖γ • z-R w‖^2 ≤ ‖γ • z+y-w‖^2 ∧
      (‖γ • z+y-w‖ ≤ σ*‖y-w‖ →
        ((1-σ)*‖y-w‖ ≤ ‖R w‖ ∧ ‖R w‖ ≤ (1+σ)*‖y-w‖) ∧
        ((1-σ)*‖y-w‖ ≤ ‖γ • z‖ ∧ ‖γ • z‖ ≤ (1+σ)*‖y-w‖) ∧
        ‖γ • z+y-w‖ ≤ σ/(1-σ)*‖R w‖ ∧ ‖γ • z‖ ≤ ‖R w‖/(1-σ))) ∧
    ∀ w, ‖R w‖ ≤ Metric.infDist w (zeros B) := by
  sorry

/-- `lem:one-step-decrease-inequality`. A graph update decreases squared distance
up to its graph error, with separate slope and residual gains under the relative test. -/
theorem one_step_decrease (B : D → Set D) (hm : MaximalMonotone B) {σ γ : ℝ}
    (hσ : 0 ≤ σ) (hs : σ < 1) (hγ : 0 < γ) (w y z p : D) (hg : z ∈ B y) (hp : p ∈ zeros B) :
    let R := fun x => x-resolvent B γ x
    let w' := w-γ • z
    ‖w'-p‖^2 ≤ ‖w-p‖^2-‖y-w‖^2+‖γ • z+y-w‖^2 ∧
    (‖γ • z+y-w‖ ≤ σ*‖y-w‖ →
      ‖w'-p‖^2 ≤ ‖w-p‖^2-γ^2*(1-σ)/(1+σ)*‖z‖^2 ∧
      ‖w'-p‖^2 ≤ ‖w-p‖^2-(1-σ)/(1+σ)*‖R w‖^2) := by
  sorry

/-- `thm:convergence-guarantee`. The squared slopes have a common energy budget,
the best original certificate decays as 1/√K, and the first terminal check occurs
within the floored budget, strictly within the unrounded budget for Kδ>0. -/
theorem outer_convergence (C : D →L[ℝ] H) (A : H → Set H)
    (hm : MaximalMonotone (reducedOperator C A)) (hS : (zeros (reducedOperator C A)).Nonempty)
    {γ σ δ : ℝ} (hγ : 0 < γ) (hσ : 0 ≤ σ) (hs : σ < 1)
    (p : OuterTrials D H) (run : p.follows C γ σ δ A) :
    let z := p.slope C γ σ δ
    let d₀ := Metric.infDist (p.w 0) (zeros (reducedOperator C A))
    (∀ K, p.reached C γ σ δ K →
      (∑ k ∈ range K, ‖γ • z k‖^2) ≤ (1+σ)*d₀^2/(1-σ) ∧
      (0 < K → ∃ k < K, ‖C (z k)‖ ≤ ‖C‖*Real.sqrt (1+σ)*d₀/(γ*Real.sqrt ((1-σ)*K)))) ∧
    (0 < δ → (∀ k, p.reached C γ σ δ k → p.returns C γ σ δ k) →
      ∃ K, p.reached C γ σ δ K ∧ p.returns C γ σ δ K ∧ ‖z K‖ ≤ δ ∧
        K ≤ ⌊(1+σ)*d₀^2/(γ^2*δ^2*(1-σ))⌋₊ ∧
        (0 < K → (K:ℝ) < (1+σ)*d₀^2/(γ^2*δ^2*(1-σ)))) := by
  sorry

/-- `cor:best-iterate-residual`. Along an infinite sequence of accepted updates the
best squared slope among the first K iterates is o(1/K), written with K=n+1. -/
theorem best_iterate_residual (B : D → Set D) (hm : MaximalMonotone B)
    (hS : (zeros B).Nonempty) {γ σ : ℝ} (hγ : 0 < γ) (hσ : 0 ≤ σ) (hs : σ < 1)
    (w y z : ℕ → D) (hg : ∀ k, z k ∈ B (y k))
    (step : ∀ k, w (k+1) = w k-γ • z k)
    (rel : ∀ k, ‖γ • z k+y k-w k‖ ≤ σ*‖y k-w k‖) :
    Tendsto (fun n : ℕ => (n+1:ℝ) *
      (range (n+1)).inf' nonempty_range_add_one (fun k => ‖z k‖^2)) atTop (𝓝 0) := by
  sorry

/-- `ex:infinite-inner-loop`. For the identity graph at w=0, the error contracts
exactly: every relative check fails, while every positive absolute tolerance
eventually succeeds. The slope (√α)^j is α^(j/2). -/
theorem infinite_inner_loop {α σ : ℝ} (ha : 0 < α) (ha' : α < 1) (hσ : 0 < σ) (hs : σ < 1) :
    let u := fun j : ℕ => (Real.sqrt α)^j
    let z := u
    let e := fun j => z j+u j
    u 0 = 1 ∧ (∀ j, z j = u j ∧ |e j|^2 = α^j*|e 0|^2 ∧ σ*|u j| < |e j|) ∧
      (∀ δ : ℝ, 0 < δ → ∃ j, |z j| ≤ δ) ∧
      (∀ (B : D → Set D), MaximalMonotone B → ∀ γ : ℝ, 0 < γ → ∀ (w : D) (y v : ℕ → D),
        w-resolvent B γ w ≠ 0 → (∀ j, v j ∈ B (y j)) →
        Tendsto (fun j => ‖γ • v j+y j-w‖) atTop (𝓝 0) →
        ∃ j, ‖γ • v j+y j-w‖ ≤ σ*‖y j-w‖) := by
  sorry

/-- `thm:error-bound-outer-convergence-guarantee`. A residual error bound contracts
squared distance at each step and bounds the stopping index by the logarithmic
ceiling, with explicit cases for small initial distance and zero contraction. -/
theorem error_bound_outer_convergence (C : D →L[ℝ] H) (A : H → Set H)
    (hm : MaximalMonotone (reducedOperator C A)) (hS : (zeros (reducedOperator C A)).Nonempty)
    {γ σ δ Λ : ℝ} (hγ : 0 < γ) (hσ : 0 ≤ σ) (hs : σ < 1) (hΛ : 1 ≤ Λ)
    (p : OuterTrials D H) (run : p.follows C γ σ δ A)
    (eb : ∀ k, p.reached C γ σ δ k → p.accepted C γ σ δ k →
      Metric.infDist (p.w k) (zeros (reducedOperator C A)) ≤
        Λ*‖p.w k-resolvent (reducedOperator C A) γ (p.w k)‖) :
    let d := fun k => Metric.infDist (p.w k) (zeros (reducedOperator C A))
    let ω := 1-(1-σ)/((1+σ)*Λ^2)
    let t := (1-σ)*γ*δ
    (∀ k, p.reached C γ σ δ k → d k^2 ≤ ω^k*d 0^2) ∧
    (0 < δ → (∀ k, p.reached C γ σ δ k → p.returns C γ σ δ k) →
      ∃ K, p.reached C γ σ δ K ∧ p.returns C γ σ δ K ∧ ‖p.slope C γ σ δ K‖ ≤ δ ∧
        (t < d 0 → 0 < ω → ω < 1 → K ≤ ⌈Real.log (d 0^2/t^2)/Real.log (1/ω)⌉₊) ∧
        (d 0 ≤ t → K = 0) ∧ (ω = 0 → t < d 0 → K ≤ 1)) := by
  sorry

end OuterPublic
end Paper

/-! ## Inner Complexity Properties -/

namespace Paper
section InnerPublic
open MeasureTheory ProbabilityTheory Finset Real
open scoped Topology
variable {H Ω : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [m : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
  {F : Filtration ℕ m}

/-- `thm:stopping-time-concentration`. Given the start of solve k, its first passing
check exists almost surely and its iteration count satisfies both conditional bounds. -/
theorem stopping_time_concentration (p : InnerParams) {J : H → H} (firm : FirmlyNonexpansive J)
    {τ : ℝ} (hτ : 0 < τ) (X : Ω → InnerPath H)
    (hist : InnerHistory μ F X J p τ) (contract : ContractsConditionally μ F X p) (k : ℕ)
    (graph : ∀ j ω, J ((X ω).d k j+(X ω).y k j)=(X ω).y k j) :
    let β ω := innerBeta p J τ ((X ω).w k) ((X ω).errorSq k 0)
    let N ω := p.s * (X ω).blocks p.σ τ k
    (∀ᵐ ω ∂μ, ∃ j, passesInner p.σ τ ((X ω).w k) ((X ω).y k j) ((X ω).d k j)) ∧
    (∀ l : ℕ, ∀ᵐ ω ∂μ, (μ⟦{v | p.s*l < N v} | F k⟧) ω ≤ min 1 (β ω*p.α^(p.s*l))) ∧
    ∀ᵐ ω ∂μ, (μ[fun v => (N v:ℝ) | F k]) ω ≤ max (log (β ω)) 0/log (1/p.α) + p.s/(1-p.α^p.s) := by
  sorry

/-! ## Warm Start Analysis -/

/-- `lem:warm-start-bounds`. The reused graph pair and next residual obey the two
sharp bounds. Each equality has a planar witness with normalized initial residual. -/
theorem warm_start_bounds {σ : ℝ} (hσ : 0 < σ) (hs : σ < 1) {J : H → H}
    (firm : FirmlyNonexpansive J) (w y d : H) (hg : J (d+y)=y) (accept : ‖d-(w-y)‖ ≤ σ*‖w-y‖) :
    ‖d+y-(w-d)‖ ≤ Gσ σ*‖w-J w‖ ∧ ‖(w-d)-J (w-d)‖ ≤ Hσ σ*‖w-J w‖ ∧
    ContinuousOn Gσ (Set.Ioo 0 1) ∧ StrictMonoOn Gσ (Set.Ioo 0 1) ∧ Hσ σ ≤ Gσ σ ∧
    (∃ (T : ℂ → ℂ) (w y d : ℂ), FirmlyNonexpansive T ∧ (∃ v, T v=v) ∧ T (d+y)=y ∧
      ‖d-(w-y)‖ ≤ σ*‖w-y‖ ∧ ‖w-T w‖=1 ∧ ‖d+y-(w-d)‖=Gσ σ) ∧
    ∃ (T : ℂ → ℂ) (w y d : ℂ), FirmlyNonexpansive T ∧ (∃ v, T v=v) ∧ T (d+y)=y ∧
      ‖d-(w-y)‖ ≤ σ*‖w-y‖ ∧ ‖w-T w‖=1 ∧ ‖(w-d)-T (w-d)‖=Hσ σ := by
  sorry

/-- `cor:beta-bound`. At a live warm start the accepted pair is already observed.
Its normalized initial error is bounded by the previous squared residual. -/
theorem beta_bound (p : InnerParams) {J : H → H} (firm : FirmlyNonexpansive J)
    {τ : ℝ} (ht : 0 < τ) (w y d : H) (hg : J (d+y)=y) (accept : ‖d-(w-y)‖ ≤ p.σ*‖w-y‖) :
    innerBeta p J τ (w-d) (‖d-((w-d)-y)‖^2) ≤
      Dσ p.σ p.C₀*‖w-J w‖^2/clippedResidual J τ (w-d) := by
  sorry

/-- `thm:total-inner-work-bound`. The expected work, including the terminal solve,
is bounded in terms of the expected accepted updates. At fixed initialization it is O(δ⁻²). -/
theorem total_inner_work_bound (p : InnerParams) {J : H → H} (firm : FirmlyNonexpansive J)
    (fixed : ∃ v, J v=v) {γ E₀ : ℝ} (hγ : 0 < γ) (w₀ : H) (X : ℝ → Ω → InnerPath H)
    (run : ∀ δ > 0, ∀ ω, (X δ ω).Follows J p.σ (γ*δ) 1)
    (hist : ∀ δ > 0, InnerHistory μ F (X δ) J p (γ*δ))
    (contract : ∀ δ > 0, ContractsConditionally μ F (X δ) p)
    (cold : ∀ δ > 0, ∀ ω, (X δ ω).w 0=w₀ ∧ (X δ ω).errorSq 0 0=E₀) :
    (∀ δ > 0, (∫ ω, (X δ ω).work p (γ*δ) ∂μ) ≤ totalBudget p (Dσ p.σ p.C₀)
      (innerBeta p J (γ*δ) w₀ E₀) (clippedResidual J (γ*δ) w₀) (γ*δ)
      (∫ ω, ((X δ ω).Kδ p.σ (γ*δ):ℝ) ∂μ)) ∧
    (fun δ => ∫ ω, (X δ ω).work p (γ*δ) ∂μ) =O[𝓝[>] 0] (fun δ : ℝ => 1/δ^2) := by
  sorry

/-- `thm:total-inner-work-concentration`. Both tail bounds use the realized work budget.
The Bernstein deviation uses Kδ⁺; the second deviation uses the realized Kδ. -/
theorem total_inner_work_concentration (p : InnerParams) {J : H → H} (firm : FirmlyNonexpansive J)
    (fixed : ∃ v, J v=v) {τ : ℝ} (ht : 0 < τ) (X : Ω → InnerPath H) (w₀ : H)
    (cold : ∀ ω, (X ω).w 0=w₀) (run : ∀ ω, (X ω).Follows J p.σ τ 1)
    (hist : InnerHistory μ F X J p τ) (contract : ContractsConditionally μ F X p)
    {η : ℝ} (hη : 0 < η) (hη1 : η < 1) :
    let K ω := (X ω).Kδ p.σ τ
    let W ω := (X ω).work p τ
    let T ω := totalBudget p (Dσ p.σ p.C₀) (innerBeta p J τ w₀ ((X ω).errorSq 0 0))
      (clippedResidual J τ w₀) τ (K ω)
    let Kmax := workCap J p.σ 1 τ w₀
    μ.real {ω | T ω+(√(2*((Kmax:ℝ)+1)*log (1/η))+log (1/η))/log (1/p.α) < W ω} ≤ η ∧
    μ.real {ω | T ω+((K ω:ℝ)+1+4*log (1/η))/(2*log (1/p.α)) < W ω} ≤ η := by
  sorry

/-- `thm:deterministic-inner-work`. Every first passing check obeys the ceiling bound.
The deterministic total preserves the cold-start ceiling and the endpoint logarithm. -/
theorem deterministic_inner_work (p : InnerParams) {J : H → H} (firm : FirmlyNonexpansive J)
    (fixed : ∃ v, J v=v) {τ : ℝ} (ht : 0 < τ) (x : InnerPath H)
    (run : x.Follows J p.σ τ 1) (contract : x.Contracts p) :
    let β k := innerBeta p J τ (x.w k) (x.errorSq k 0)
    let a := log (1/p.α)
    (∀ k, ∃ j ≤ ⌈max (log (β k)) 0/(p.s*a)⌉₊,
      IsLeast {i | passesInner p.σ τ (x.w k) (x.y k i) (x.d k i)} j) ∧
    x.work p τ ≤ p.s*⌈max (log (β 0)) 0/(p.s*a)⌉₊ +
      x.Kδ p.σ τ*(p.s+log (Dσ p.σ p.C₀)/a) + log (clippedResidual J τ (x.w 0)/τ^2)/a := by
  sorry

variable {G : Type*} [NormedAddCommGroup G] [InnerProductSpace ℝ G] [CompleteSpace G] [CompleteSpace H]

/-- `prop:relaxed-inexact-ppm`. Every accepted relaxed update decreases squared distance.
The first terminal pair has the original certificate, and the relaxed warm-start constant
gives the expected, both high-probability, and deterministic work bounds. -/
theorem relaxed_inexact_ppm (p : InnerParams) (C : H →L[ℝ] G) (A : G → Set G)
    (hm : MaximalMonotone (reducedOperator C A)) (zero : (zeros (reducedOperator C A)).Nonempty)
    {γ θ E₀ : ℝ} (hγ : 0 < γ) (hθ : 0 < θ) (_hθ2 : θ < 2) (hadm : p.σ < (2-θ)/θ)
    (w₀ : H) (X : ℝ → Ω → InnerPath H)
    (run : ∀ δ > 0, ∀ ω, (X δ ω).Follows (resolvent (reducedOperator C A) γ) p.σ (γ*δ) θ)
    (hist : ∀ δ > 0, InnerHistory μ F (X δ) (resolvent (reducedOperator C A) γ) p (γ*δ))
    (contract : ∀ δ > 0, ContractsConditionally μ F (X δ) p)
    (cold : ∀ δ > 0, ∀ ω, (X δ ω).w 0=w₀ ∧ (X δ ω).errorSq 0 0=E₀) :
    let B := reducedOperator C A
    let J := resolvent B γ
    let D := Drelaxed p.σ θ p.C₀
    let c := θ*(2/(1+p.σ)-θ)
    0 < c ∧
    (∀ δ > 0, ∀ᵐ ω ∂μ, let x := X δ ω; let τ := γ*δ; let K := x.Kδ p.σ τ
      let y := x.y K (x.blocks p.σ τ K)
      K ≤ ⌊Metric.infDist w₀ (zeros B)^2/(c*τ^2)⌋₊ ∧
      (∀ k < K, ∀ v ∈ zeros B, ‖x.w (k+1)-v‖^2 ≤ ‖x.w k-v‖^2-c*‖x.exitSlope p.σ τ k‖^2) ∧
      ∃ u z, C.adjoint u=y ∧ γ • z=x.exitSlope p.σ τ K ∧ ‖z‖ ≤ δ ∧ C z ∈ A u ∧
        Metric.infDist 0 (A u) ≤ ‖C z‖ ∧ ‖C z‖ ≤ ‖C‖*δ ∧ ‖y-J y‖ ≤ τ) ∧
    (∀ δ > 0, (∫ ω, (X δ ω).work p (γ*δ) ∂μ) ≤ totalBudget p D (innerBeta p J (γ*δ) w₀ E₀)
      (clippedResidual J (γ*δ) w₀) (γ*δ) (∫ ω, ((X δ ω).Kδ p.σ (γ*δ):ℝ) ∂μ)) ∧
    (fun δ => ∫ ω, (X δ ω).work p (γ*δ) ∂μ) =O[𝓝[>] 0] (fun δ : ℝ => 1/δ^2) ∧
    (∀ δ > 0, ∀ η ∈ Set.Ioo (0:ℝ) 1, concentrationEstimate μ (X δ) p J w₀ θ (γ*δ) D η) ∧
    ((∀ δ > 0, ∀ ω, (X δ ω).Contracts p) →
      (∀ δ > 0, ∀ ω, deterministicEstimate (X δ ω) p J (γ*δ) D) ∧
      ∀ ω, (fun δ => (X δ ω).work p (γ*δ)) =O[𝓝[>] 0] (fun δ : ℝ => 1/δ^2)) := by
  sorry

end InnerPublic
end Paper

/-! ## Selection of Parameters -/

namespace Paper
section StridePublic
open MeasureTheory ProbabilityTheory Real

/-- `lem:check-frequency-s-star`. The expected sum of initialization, outer,
inner, and test costs is bounded by U(s). One of the two neighboring positive
integers of the continuous minimizer minimizes U over all positive integer strides. -/
theorem check_frequency_s_star {H Ω : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [m : MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] (F : Filtration ℕ m)
    (J : H → H) (hJ : FirmlyNonexpansive J) (fixed : {w | J w = w}.Nonempty)
    (p : InnerParams) {τ : ℝ} (ht : 0 < τ) (X : Ω → InnerPath H)
    (hist : InnerHistory μ F X J p τ) (run : ∀ ω, (X ω).Follows J p.σ τ 1)
    (contract : ContractsConditionally μ F X p) (w₀ : H) (E₀ : ℝ)
    (cold : ∀ ω, (X ω).w 0 = w₀ ∧ (X ω).errorSq 0 0 = E₀)
    (K_up : ℝ) (hK : (∫ ω, ((X ω).Kδ p.σ τ:ℝ) ∂μ) ≤ K_up)
    (c_init c_out c_in c_test : ℝ) (ho : 0 ≤ c_out) (hi : 0 ≤ c_in) (hc : 0 ≤ c_test) :
    let a := log (1/p.α)
    let β₀ := innerBeta p J τ w₀ E₀
    let N' := (K_up*log (Dσ p.σ p.C₀)+max (log β₀) 0+log (clippedResidual J τ w₀/τ^2))/a
    let Ntot := fun s : ℕ => (K_up+1)*((s:ℝ)+1/a)+N'
    let U := fun s : ℕ => c_init+c_out*(K_up+1)+c_in*Ntot s+c_test*(K_up+1+Ntot s/s)
    let sStar := √(c_test*(N'+(K_up+1)/a)/(c_in*(K_up+1)))
    (∫ ω, (X ω).cost p τ c_init c_out c_in c_test ∂μ) ≤ U p.s ∧
      (0 < c_in → 0 < c_test →
        ∃ n ∈ ({max 1 ⌊sStar⌋₊, ⌈sStar⌉₊} : Finset ℕ), 0 < n ∧ ∀ m : ℕ, 0 < m → U n ≤ U m) := by
  sorry

end StridePublic
end Paper

/-! ## Application to First-Order Methods -/

namespace Paper
section FirstOrderApplications
open Applications.Proximal Applications.Splitting
open OuterConvergence Applications.ADMM Applications.ConvexProx Set Real
open scoped InnerProductSpace

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]

/-! ## Proximal Point Method -/

/-- `prop:optimal-sigma-gradient-descent-inside-ppm`. For any proximal center and
warm start, GD has the stated squared graph-residual envelope. The two total-work bounds
have the leading coefficient, unique optimizer, and logarithmic remainder in `ProximalWork`. -/
theorem proximal_gradient_descent (f : H → ℝ) (G : H → H) (L γ : ℝ)
    (hL : 0 < L) (hγ : 0 < γ) (hc : ConvexOn ℝ univ f)
    (hg : ∀ x, HasGradientAt f (G x) x) (hl : ∀ x y, ‖G x-G y‖ ≤ L*‖x-y‖)
    (w₀ w : H) (s : ℕ) (x : ℕ → H)
    (hstep : ∀ l, x (l+1) = x l - (2*γ/(γ*L+2)) • (G (x l)+γ⁻¹ • (x l-w))) :
    let α := (γ*L/(γ*L+2))^2
    let C₀ := (1+γ*L)^2
    (∀ l, ‖γ • G (x l)+x l-w‖^2 ≤ C₀*α^l*‖γ • G (x 0)+x 0-w‖^2) ∧
      ProximalWork γ α C₀ (Metric.infDist w₀ {v | G v = 0}) s := by
  sorry

/-- `prop:optimal-sigma-accelerated-gradient-inside-ppm`. Accelerated GD resets
momentum at each outer step. Its graph residual contracts with C₀ = 2κ, and its
work has the unique optimal σ and logarithmic remainder of `ProximalWork`. -/
theorem proximal_accelerated_gradient (f : H → ℝ) (G : H → H) (L γ : ℝ)
    (hL : 0 < L) (hγ : 0 < γ) (hc : ConvexOn ℝ univ f)
    (hg : ∀ x, HasGradientAt f (G x) x) (hl : ∀ x y, ‖G x-G y‖ ≤ L*‖x-y‖)
    (w₀ w : H) (s : ℕ) (x prev : ℕ → H) (hreset : prev 0 = x 0)
    (hprev : ∀ l, prev (l+1) = x l)
    (hstep : ∀ l, let t := sqrt (1+γ*L)
                  let v := x l+((t-1)/(t+1)) • (x l-prev l)
                  x (l+1) = v-(L+1/γ)⁻¹ • (G v+γ⁻¹ • (v-w))) :
    let κ := 1+γ*L
    let α := 1-1/sqrt κ
    (∀ l, ‖γ • G (x l)+x l-w‖^2 ≤ (2*κ)*α^l*‖γ • G (x 0)+x 0-w‖^2) ∧
      ProximalWork γ α (2*κ) (Metric.infDist w₀ {v | G v = 0}) s := by
  sorry

/-! ## Douglas–Rachford -/

/-- `alg:inexact-drs`, proved in `sec:drs-proof`. The maximal lifted and reduced
Douglas–Rachford graphs give the stopping tests, step, and terminal inclusion certificate.
The two component memberships describe the first graph pair and the exact second resolvent. -/
theorem douglas_rachford_specialization (A₁ A₂ : H → Set H) (τ : ℝ) (hτ : 0 < τ)
    (h₁ : MaximalMonotoneGraph A₁) (h₂ : MaximalMonotoneGraph A₂) :
    let A := scaledGraph τ A₁
    let B := scaledGraph τ A₂
    let R := Applications.Splitting.Graph A B (fun _ => 0) 1
    MaximalMonotoneGraph (blockGraph (.id ℝ H) (.id ℝ H) A B) ∧
    MaximalMonotoneGraph R ∧
    (∀ w, ∃ x y v d, Applications.Splitting.Lift A B (fun _ => 0) 1 x y v d ∧ w = d+(x-y+v)) ∧
    (∀ x, (∃ y v, Applications.Splitting.Lift A B (fun _ => 0) 1 x y v 0) ↔
      ∃ u ∈ A₁ x, -u ∈ A₂ x) ∧
    ∀ w x y u, u ∈ A₁ x → x-τ • u-y ∈ B y →
      R (y+τ • u) (x-y) ∧ (x-y)+(y+τ • u)-w = x+τ • u-w ∧
      w-(x-y) = w+y-x ∧
      ∀ δ, ‖x-y‖ ≤ δ →
        let v := τ⁻¹ • (x-y)-u
        v ∈ A₂ y ∧ ‖u+v‖ = ‖x-y‖/τ ∧ ‖u+v‖ ≤ δ/τ := by
  sorry

/-! ## ADMM -/

/-- `prop:admm`. A KKT point, closed proper convex objectives, and full column rank
when ρ=0 give a maximal lifted graph with a zero, surjective projection and full
resolvent range. `ADMMTests` expresses the algorithm and the terminal KKT bounds.
The finite-dimensional Hilbert spaces represent the paper's Euclidean spaces. -/
theorem admm_specialization {X Y : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [CompleteSpace X] [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
    [FiniteDimensional ℝ Y] [CompleteSpace Y] (f : Objective X) (g : Objective Y) (E : X →L[ℝ] Y)
    {c ρ : ℝ} (hc : 0 < c) (hρ : 0 ≤ ρ) (hrank : ρ = 0 → Function.Injective E)
    (hkkt : ∃ x z, E x = z ∧ ∃ a ∈ subgradient f.dom f.val x,
      ∃ b ∈ subgradient g.dom g.val z, a+E.adjoint b = 0) :
    let r := sqrt ρ
    let A := f.slope c
    let B := g.slope c
    MaximalMonotoneGraph (blockGraph E E.adjoint A B) ∧
    (∃ U, blockGraph E E.adjoint A B U 0) ∧
    (∀ w t, ∃ x z v d s, Applications.ADMM.Lift E.adjoint E A B r x z v d s ∧
      w = d+(E x-z+v) ∧ r • t = s+r • x) ∧
    (0 < ρ → (∀ W : WithLp 2 (Y × X), ∃ x z v, W = WithLp.toLp 2 (E x-z+v,r • x)) ∧
      MaximalMonotoneGraph (Reduced E E.adjoint A B r)) ∧
    (ρ = 0 → (∀ w : Y, ∃ x z v, w = E x-z+v) ∧ MaximalMonotoneGraph (ReducedZero E E.adjoint A B)) ∧
    ADMMTests f g E c r := by
  sorry

/-! ## Inexact Davis–Yin -/

/-- `prop:davis-yin`. The lifted zero equations, existentially projected graph, relaxed
resolvent, graph-residual tests, and terminal certificate for the three-operator inclusion.
The equivalences defining J₁ and J₂ identify the usual resolvents at scale τ. -/
theorem davis_yin_specialization (A₁ A₂ : H → Set H) (F : H → H) {L₃ τ θ : ℝ}
    (h₁ : MaximalMonotoneGraph A₁) (h₂ : MaximalMonotoneGraph A₂)
    (hL : 0 < L₃) (hF : ∀ x y, ‖F x-F y‖^2 ≤ L₃*⟪F x-F y,x-y⟫_ℝ)
    (hτ : 0 < τ) (_hstepsize : τ < 2/L₃) (hθ : 0 < θ) (hpar : θ ≤ 1-τ*L₃/4) :
    let A := scaledGraph τ A₁
    let B := scaledGraph τ A₂
    let Lift := Applications.Splitting.Lift A B (fun x => τ • F x) θ
    let R := Applications.Splitting.Graph A B (fun x => τ • F x) θ
    let P := fun U : H × H × H => U.1-U.2.1+U.2.2
    Function.Surjective P ∧
    (∀ x y v, Lift x y v 0 ↔ x = y ∧ v-x ∈ A x ∧ x-v-τ • F x ∈ B x) ∧
    {p | R p 0} = P '' {U | Lift U.1 U.2.1 U.2.2 0} ∧
    ((∃ p, R p 0) ↔ ∃ x u, u ∈ A₁ x ∧ -u-F x ∈ A₂ x) ∧
    MaximalMonotoneGraph R ∧
    ∃ J₁ J₂ : H → H, (∀ w x, J₁ w = x ↔ w-x ∈ A x) ∧ (∀ w x, J₂ w = x ↔ w-x ∈ B x) ∧
      (∀ x y v ζ, Lift x y v ζ ↔ ∃ u ∈ A₁ x, y = J₂ (x-τ • u-τ • F x) ∧
          v = τ • u-θ • x+(1+θ) • y ∧ ζ = θ • (x-y)) ∧
      (∀ p ζ, R p ζ ↔ ∃ x y v, P (x,y,v) = p ∧ Lift x y v ζ) ∧
      (∀ w, let x := J₁ w
            let y := J₂ (2 • x-w-τ • F x)
            OuterConvergence.Resolves R 1 w (w-θ • (x-y))) ∧
      ∀ w x u, u ∈ A₁ x →
        let y := J₂ (x-τ • u-τ • F x)
        let ζ := θ • (x-y)
        let p := (1-θ) • x+θ • y+τ • u
        R p ζ ∧ ζ+p-w = x+τ • u-w ∧
        ∀ δ, ‖ζ‖ ≤ δ →
          let v := τ⁻¹ • (x-y)-u-F x
          v ∈ A₂ y ∧ ‖x-y‖ ≤ δ/θ ∧ ‖u+v+F x‖ = ‖x-y‖/τ ∧ ‖x-y‖/τ ≤ δ/(τ*θ) := by
  sorry

end FirstOrderApplications
end Paper

/-! ## Tightness of Bounds -/

namespace Paper
section Tightness
open Real Finset

/-- `prop:necessary-logarithm`. One fixed scalar quadratic and one gradient-descent
initialization give one outer update and the exact logarithmic work for every tolerance.
The difference from the total-work bound is uniformly bounded. -/
theorem necessary_logarithm (p : InnerParams) (hC : p.C₀ = 1) :
    ∃ μ > 0, ∃ η > 0, ∃ x : TrialSequence ℝ, ∃ M : ℝ,
      StrongConvexOn Set.univ μ (fun y : ℝ => μ/2*y^2) ∧
      (∀ k l, x.z k l = μ*x.y k l ∧
        x.y k (l+1) = x.y k l - η*((1+μ)*x.y k l-x.w k)) ∧
      x.contracts p.α ∧ ∀ δ ∈ Set.Ioo (0:ℝ) 1,
        let J := fun w : ℝ => w/(1+μ)
        let K := (x.atStride p.s).Kδ p.σ δ
        let W := (x.atStride p.s).work p δ
        let B := totalBudget p (Dσ p.σ p.C₀) (innerBeta p J δ (x.w 0) ((x.atStride p.s).errorSq 0 0))
          (clippedResidual J δ (x.w 0)) δ K
        (∃ n, x.stopsAt p.σ δ p.s K n) ∧ K = 1 ∧
        W = (p.s:ℝ)*⌈log (1/δ^2)/(p.s*log (1/p.α))⌉₊ ∧ 0 ≤ B-W ∧ B-W ≤ M := by
  sorry

/-- `prop:quadratic-accuracy-lower-bound`. In the real Euclidean plane (in coordinates
1 and i), a family at unit initial distance has exact work of order δ⁻². The constant
bounding the scaled total-work estimate is chosen before δ. -/
theorem quadratic_accuracy_lower_bound (p : InnerParams) (hs : p.s = 1) (hC : p.C₀ = 1) :
    ∃ M : ℝ, ∀ δ ∈ Set.Ioo (0:ℝ) (1/2), ∃ B J : ℂ → ℂ, ∃ x : TrialSequence ℂ,
      MaximalMonotone (fun y => {B y}) ∧ (∀ w, J w+B (J w) = w) ∧
      Metric.infDist (x.w 0) {y | B y = 0} = 1 ∧ (∀ k l, x.z k l = B (x.y k l)) ∧
      x.contracts p.α ∧
        let K := (x.atStride p.s).Kδ p.σ δ
        let W := (x.atStride p.s).work p δ
        (∃ n, x.stopsAt p.σ δ p.s K n) ∧ W = (K:ℝ)+1 ∧
        K+1 = ⌈log 4/log (1+4*δ^2)⌉₊ ∧ log 4/(4*δ^2) ≤ W ∧
        totalBudget p (Dσ p.σ p.C₀) (innerBeta p J δ (x.w 0) ((x.atStride p.s).errorSq 0 0))
          (clippedResidual J δ (x.w 0)) δ K * δ^2 ≤ M := by
  sorry

end Tightness
end Paper
