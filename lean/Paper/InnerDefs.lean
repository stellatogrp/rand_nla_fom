import Mathlib

/-! Notation for Sections 4 and Appendix A. The scaled graph slope is d = γz,
the scaled tolerance is τ = γδ, and check j takes place after sj inner iterations.
A path records candidates even after the first passing check, as in the contraction
assumption. Only the prefix through the first terminal solve contributes work. -/
namespace Paper
open MeasureTheory ProbabilityTheory Finset Real
noncomputable section

/-- Parameters in assumption:inner-work-contraction and alg:stopping-time-algorithm. -/
structure InnerParams where
  σ : ℝ
  α : ℝ
  C₀ : ℝ
  s : ℕ
  hσ : 0 < σ
  hσ1 : σ < 1
  hα : 0 < α
  hα1 : α < 1
  hC₀ : 1 ≤ C₀
  hs : 0 < s

/-- eq:warm-start-constant, written as the square root of its three squared branches. -/
def Gσ (σ : ℝ) := √(if σ ≤ (√13-1)/4 then (1+2*σ)^2
  else if σ ≤ (√7-1)/2 then 12*(1-σ^2)/(3-4*σ^2) else ((2*σ-1)/(1-σ))^2)
def Hσ (σ : ℝ) := √(1/(1-σ^2))
/-- eq:D-definition and eq:relaxed-ppm-warm-constants. -/
def Dσ (σ C₀ : ℝ) := C₀*((1+σ)/σ)^2*(Gσ σ)^2
def Drelaxed (σ θ C₀ : ℝ) := (1+σ)^2*C₀*((σ+θ)/(1-σ))^2/σ^2

/-- eq:total-inner-work-bound. Here r₀ is the clipped *squared* initial residual. -/
def totalBudget (p : InnerParams) (D β₀ r₀ τ m : ℝ) :=
  let c := (p.s:ℝ)/(1-p.α^p.s)
  let a := log (1/p.α)
  (c+max (log β₀) 0/a) + m*(c+log D/a) + log (r₀/τ^2)/a

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- The clipped squared residual and normalized initial error in thm:stopping-time-concentration. -/
def clippedResidual (J : H → H) (τ : ℝ) (w : H) := (max ‖w-J w‖ τ)^2
def innerThreshold (J : H → H) (σ τ : ℝ) (w : H) := σ/(1+σ)*max ‖w-J w‖ τ
def innerBeta (p : InnerParams) (J : H → H) (τ : ℝ) (w : H) (e₀ : ℝ) :=
  p.C₀*e₀/(innerThreshold J p.σ τ w)^2

/-- The two tests of alg:stopping-time-algorithm, in reduced coordinates. -/
def passesInner (σ τ : ℝ) (w y d : H) :=
  ‖d‖ ≤ τ ∨ ‖d-(w-y)‖ ≤ σ*‖w-y‖

/-- Least passing index, assigned zero on paths that never pass. The theorems
prove these exceptional paths form a null set under the stochastic contraction. -/
def firstCheck (P : ℕ → Prop) : ℕ := by
  classical
  exact if h : ∃ j, P j then Nat.find h else 0

/-- Candidates at outer solve k and check j. -/
structure InnerPath (H : Type*) where
  w : ℕ → H
  y : ℕ → ℕ → H
  d : ℕ → ℕ → H

namespace InnerPath
variable (x : InnerPath H)
def blocks (σ τ : ℝ) (k : ℕ) := firstCheck (fun j => passesInner σ τ (x.w k) (x.y k j) (x.d k j))
def exitSlope (σ τ : ℝ) (k : ℕ) := x.d k (x.blocks σ τ k)
def Kδ (σ τ : ℝ) := firstCheck (fun k => ‖x.exitSlope σ τ k‖ ≤ τ)
def work (p : InnerParams) (τ : ℝ) :=
  ∑ k ∈ range (x.Kδ p.σ τ+1), (p.s:ℝ)*(x.blocks p.σ τ k:ℝ)
def errorSq (k j : ℕ) := ‖x.d k j-(x.w k-x.y k j)‖^2

/-- The graph condition, the relaxed update (θ=1 for ordinary PPM), and the
reuse of its accepted pair at each live update of alg:stopping-time-algorithm. -/
structure Follows (J : H → H) (σ τ θ : ℝ) : Prop where
  graph : ∀ k j, J (x.d k j + x.y k j) = x.y k j
  advance : ∀ k, (∀ i ≤ k, τ < ‖x.exitSlope σ τ i‖) →
    x.w (k+1) = x.w k - θ • x.exitSlope σ τ k ∧
    x.y (k+1) 0 = x.y k (x.blocks σ τ k) ∧ x.d (k+1) 0 = x.exitSlope σ τ k

/-- Pointwise contraction in thm:deterministic-inner-work. -/
def Contracts (p : InnerParams) := ∀ k j,
  x.errorSq k j ≤ p.C₀*p.α^(p.s*j)*x.errorSq k 0
end InnerPath

variable {Ω : Type*} [m : MeasurableSpace Ω]

/-- Measurability of the observed checks, survival, and start-of-solve data.
The residuals at each check have a finite second moment so their real
conditional expectations in assumption:inner-work-contraction are defined. -/
structure InnerHistory (μ : Measure Ω) (F : Filtration ℕ m) (X : Ω → InnerPath H)
    (J : H → H) (p : InnerParams) (τ : ℝ) : Prop where
  checks : ∀ k, Measurable[F (k+1)] (fun ω => (X ω).blocks p.σ τ k)
  live : ∀ k, MeasurableSet[F k] {ω | k ≤ (X ω).Kδ p.σ τ}
  failure : ∀ k j, MeasurableSet {ω | ¬passesInner p.σ τ ((X ω).w k) ((X ω).y k j) ((X ω).d k j)}
  threshold : ∀ k, StronglyMeasurable[F k] (fun ω => (innerThreshold J p.σ τ ((X ω).w k))^2)
  cold : ∀ k, StronglyMeasurable[F k] (fun ω => (X ω).errorSq k 0)
  variance : ∀ k j, Integrable (fun ω => (X ω).errorSq k j) μ

/-- assumption:inner-work-contraction, conditioned on the start of each solve.
The initial pair is already observable at this time, by InnerHistory.cold. -/
def ContractsConditionally (μ : Measure Ω) (F : Filtration ℕ m) (X : Ω → InnerPath H)
    (p : InnerParams) := ∀ k j, μ[fun ω => (X ω).errorSq k j | F k] ≤ᵐ[μ]
      fun ω => p.C₀*p.α^(p.s*j)*(X ω).errorSq k 0

/-- Kδ⁺ in eq:relaxed-ppm-outer-bound, with θ=1 for ordinary PPM. -/
def workCap (J : H → H) (σ θ τ : ℝ) (w : H) : ℕ :=
  ⌊Metric.infDist w {v | J v = v}^2/(θ*(2/(1+σ)-θ)*τ^2)⌋₊

/-- eq:deterministic-per-step and eq:deterministic-total, parameterized by the
ordinary or relaxed warm-start constant D. -/
def deterministicEstimate (x : InnerPath H) (p : InnerParams) (J : H → H) (τ D : ℝ) :=
  let β k := innerBeta p J τ (x.w k) (x.errorSq k 0)
  let a := log (1/p.α)
  (∀ k, ∃ j ≤ ⌈max (log (β k)) 0/(p.s*a)⌉₊,
    IsLeast {i | passesInner p.σ τ (x.w k) (x.y k i) (x.d k i)} j) ∧
  x.work p τ ≤ p.s*⌈max (log (β 0)) 0/(p.s*a)⌉₊ +
    x.Kδ p.σ τ*(p.s+log D/a) + log (clippedResidual J τ (x.w 0)/τ^2)/a

/-- eq:total-work-bernstein and eq:total-work-realized-count for one tolerance. -/
def concentrationEstimate (μ : Measure Ω) (X : Ω → InnerPath H) (p : InnerParams)
    (J : H → H) (w₀ : H) (θ τ D η : ℝ) :=
  let K ω := (X ω).Kδ p.σ τ
  let W ω := (X ω).work p τ
  let T ω := totalBudget p D (innerBeta p J τ w₀ ((X ω).errorSq 0 0))
    (clippedResidual J τ w₀) τ (K ω)
  let Kmax := workCap J p.σ θ τ w₀
  μ.real {ω | T ω+(√(2*((Kmax:ℝ)+1)*log (1/η))+log (1/η))/log (1/p.α) < W ω} ≤ η ∧
  μ.real {ω | T ω+((K ω:ℝ)+1+4*log (1/η))/(2*log (1/p.α)) < W ω} ≤ η

end
end Paper
