import PPM.Outer
import PPM.Gradient
import PPM.Inner
import PPM.CancellationGD
import PPM.Cancellation

/-! Independent proofs of the results of `tex/ppm.tex` in manuscript order. -/
namespace PPM
open Finset Real

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (p : Problem E)

/-! ## Analysis of a relatively inexact proximal point method -/

/-- `lem:exact-inexact-graph-pair-inequalities`. Firmness, both identities, and
the two squared error components at an arbitrary candidate. -/
theorem exact_inexact_graph_pair_inequalities (x w : E) :
    FirmlyNonexpansive p.prox ∧ FirmlyNonexpansive p.R ∧
    p.prox (w + p.γ • p.g w) = w ∧ p.R (w + p.γ • p.g w) = p.γ • p.g w ∧
    ‖w-p.prox x‖^2 + ‖p.γ • p.g w-p.R x‖^2 ≤ ‖p.e x w‖^2 := by
  exact p.components x w

/-- `lem:exact-graph-pair-relative-error-inequalities`. Relative accuracy
controls the exact residual, scaled gradient and error. -/
theorem exact_graph_pair_relative_error_inequalities (σ : ℝ) (hσ : 0 ≤ σ) (hs : σ < 1)
    (x w : E) (ht : ‖p.e x w‖ ≤ σ*‖w-x‖) :
    ((1-σ)*‖w-x‖ ≤ ‖p.R x‖ ∧ ‖p.R x‖ ≤ (1+σ)*‖w-x‖) ∧
    ((1-σ)*‖w-x‖ ≤ ‖p.γ • p.g w‖ ∧ ‖p.γ • p.g w‖ ≤ (1+σ)*‖w-x‖) ∧
    ‖p.e x w‖ ≤ σ/(1-σ)*‖p.R x‖ ∧ ‖p.γ • p.g w‖ ≤ ‖p.R x‖/(1-σ) ∧
    ‖p.R x‖ ≤ Metric.infDist x p.minimizers := by
  exact p.relative σ hσ hs x w ht

/-- `lem:one-step-decrease-inequality`. The gap at w enters both the
unconditional inequality and its relative-error consequence. -/
theorem one_step_decrease_inequality (x w u : E) (hu : u ∈ p.minimizers)
    (σ : ℝ) (hσ : 0 ≤ σ) (hs : σ < 1) :
    ‖x-p.γ • p.g w-u‖^2 + 2*p.γ*(p.f w-p.f u) ≤ ‖x-u‖^2 - ‖x-w‖^2 + ‖p.e x w‖^2 ∧
    (‖p.e x w‖ ≤ σ*‖w-x‖ →
      ‖x-p.γ • p.g w-u‖^2 + 2*p.γ*(p.f w-p.f u) +
        (1-σ)/(1+σ)*‖p.γ • p.g w‖^2 ≤ ‖x-u‖^2) := by
  exact p.decrease x w u hu σ hσ hs

/-- `thm:convergence-guarantee`. The sum and best gap hold on any accepted
prefix. Finite reached solves imply a terminal return and both count bounds. -/
theorem convergence_guarantee {σ δ : ℝ} (r : Run p σ δ)
    (hσ : 0 ≤ σ) (hs : σ < 1) (hd : 0 < δ) (hf : r.Follows) (u : E) (hu : u ∈ p.minimizers) :
    (∀ K, r.reached K →
      (∑ k ∈ range K, (2*p.γ*(p.f (r.candidate k)-p.f u) +
        (1-σ)/(1+σ)*‖p.γ • p.g (r.candidate k)‖^2)) ≤ Metric.infDist (r.x 0) p.minimizers ^ 2 ∧
      (∀ hK : 0 < K, (range K).inf' (nonempty_range_iff.mpr hK.ne')
        (fun k => p.f (r.candidate k)-p.f u) ≤
          Metric.infDist (r.x 0) p.minimizers ^ 2 / (2*p.γ*K))) ∧
    ((∀ k, r.reached k → r.exits k) → ∃ K, r.terminal K ∧
      K ≤ ⌊(1+σ) * Metric.infDist (r.x 0) p.minimizers ^ 2 / (p.γ^2*δ^2*(1-σ))⌋₊ ∧
      (0 < K → (K:ℝ) < (1+σ) * Metric.infDist (r.x 0) p.minimizers ^ 2 / (p.γ^2*δ^2*(1-σ)))) := by
  refine ⟨fun K hk => ?_, r.termination hσ hs hd hf⟩
  obtain ⟨hsum, best⟩ := r.energy hσ hs hf u hu K hk
  refine ⟨hsum, fun hK => ?_⟩
  rw [Finset.inf'_le_iff]
  simpa only [mem_range] using best hK

/-! ## Inner Work Analysis -/

/-- `prop:gd-inner-work-analysis`. GD with step 2/(γL+2) contracts
the squared first-order residual up to the factor (1+γL)². -/
theorem gd_inner_work_analysis (x : E) (w : ℕ → E)
    (step : ∀ i, w (i+1) = w i - (2/(p.γ*p.L+2)) • p.e x (w i)) (ℓ : ℕ) :
    let α := (p.γ*p.L/(p.γ*p.L+2))^2
    ‖p.e x (w ℓ)‖^2 ≤ (1+p.γ*p.L)^2 * α^ℓ * ‖p.e x (w 0)‖^2 := by
  exact (p.gd x w step ℓ).2

/-- `prop:agd-inner-work-analysis`. Accelerated GD with the previous
iterate reset to w⁰ at the start of this solve. -/
theorem agd_inner_work_analysis (x : E) (w prev : ℕ → E)
    (reset : prev 0 = w 0) (shift : ∀ i, prev (i+1) = w i)
    (step : ∀ i, let t := √(1+p.γ*p.L)
                 let y := w i + ((t-1)/(t+1)) • (w i-prev i)
                 w (i+1) = y - (1+p.γ*p.L)⁻¹ • p.e x y) (ℓ : ℕ) :
    ‖p.e x (w ℓ)‖^2 ≤ 2*(1+p.γ*p.L)*(1-1/√(1+p.γ*p.L))^ℓ * ‖p.e x (w 0)‖^2 := by
  exact p.agd x w prev reset shift step ℓ

/-- `lem:warm-start-bounds`. Reusing w at the updated center controls
its starting error and the change in the exact residual. -/
theorem warm_start_bounds (σ : ℝ) (hσ : 0 ≤ σ) (hs : σ < 1)
    (x w : E) (ht : ‖p.e x w‖ ≤ σ * ‖w-x‖) :
    ‖p.e (x - p.γ • p.g w) w‖ ≤ G σ * ‖p.R x‖ ∧
    ‖p.R (x - p.γ • p.g w)‖ ≤ H σ * ‖p.R x‖ := by
  exact p.warm σ hσ hs x w ht

/-- `prop:deterministic-per-step`. Existence and bounds for the first
passing check, including index zero. One inner step separates successive checks. -/
theorem deterministic_per_step {σ δ C₀ α : ℝ} (r : Run p σ δ)
    (hσ : 0 < σ) (_hs : σ < 1) (hd : 0 < δ) (hC : 1 ≤ C₀)
    (ha : 0 < α) (ha' : α < 1) (k : ℕ) (hc : r.Contracts C₀ α k) :
    IsLeast {ℓ | r.passes k ℓ} (r.N k) ∧
    r.N k ≤ ⌈logPlus (r.β C₀ k) / log (1/α)⌉₊ ∧
    (⌈logPlus (r.β C₀ k) / log (1/α)⌉₊ : ℝ) ≤ 1 + logPlus (r.β C₀ k) / log (1/α) := by
  rw [r.logPlus_β hC k]
  exact r.per_step p.firm p.graph hσ hd hC ha ha' k hc

/-- `lem:beta-bound`. Every reached solve after the first, including
the terminal solve, starts with the preceding accepted candidate. -/
theorem beta_bound {σ δ C₀ : ℝ} (r : Run p σ δ) (hf : r.Follows)
    (hσ : 0 < σ) (hs : σ < 1) (hd : 0 < δ) (hC : 1 ≤ C₀)
    (k : ℕ) (hk : r.reached (k+1)) :
    r.β C₀ (k+1) ≤ D σ C₀ * ‖p.R (r.x k)‖^2 / r.radiusSq (k+1) := by
  rw [r.radiusSq_eq hd]
  exact r.beta_bound p.firm p.graph hf hσ hs hd hC k hk

/-- `thm:deterministic-total`. Termination and the sum of all inner
steps through the terminal solve, charging the first solve only once. -/
theorem deterministic_total {σ δ C₀ α : ℝ} (r : Run p σ δ) (hf : r.Follows)
    (hσ : 0 < σ) (hs : σ < 1) (hd : 0 < δ) (hC : 1 ≤ C₀)
    (ha : 0 < α) (ha' : α < 1) (hc : ∀ k, r.reached k → r.Contracts C₀ α k) :
    ∃ K, r.terminal K ∧
      ∑ k ∈ range (K+1), (r.N k : ℝ) ≤
        (⌈logPlus (r.β C₀ 0) / log (1/α)⌉₊ : ℝ) +
        K*(1+log (D σ C₀)/log (1/α)) + log (r.radiusSq 0/(p.γ^2*δ^2))/log (1/α) := by
  have exits (k : ℕ) (hk : r.reached k) : r.exits k :=
    ⟨r.N k, (deterministic_per_step p r hσ hs hd hC ha ha' k (hc k hk)).1.1⟩
  obtain ⟨K, hK, _⟩ := r.termination hσ.le hs hd hf exits
  refine ⟨K, hK, ?_⟩
  rw [r.logPlus_β hC 0, r.radiusSq_eq hd, ← mul_pow]
  exact r.total p.firm p.graph hf hσ hs hd hC ha ha' hc K hK

/-! ### Parameter Selection -/

open Cancellation

/-- `ex:gd-cancellation`. The quadratic admits a GD-driven run, and every such
run returns its minimizer in three gradient evaluations. The first possible GD
hit is at step 16 (17 evaluations), or step 24 (25 evaluations) for t = 1/L. -/
theorem gd_cancellation :
    (∃ q : Problem V, q.f = f ∧ q.g = Cancellation.H ∧ q.L = 1 ∧ q.γ = γ ∧
      (∃ r : Run q σ δ, usesGD r) ∧
      (∀ r : Run q σ δ, usesGD r →
        r.terminal 3 ∧ r.candidate 3 = 0 ∧ r.candidate 3 ∈ q.minimizers ∧
        (r.N 0, r.N 1, r.N 2, r.N 3) = (1, 0, 0, 1) ∧
        1 + ∑ k ∈ range 4, r.N k = 3)) ∧
    (∀ t : ℝ, 0 < t → ∀ n : ℕ, n < 16 → δ < ‖Cancellation.H (gd t n)‖) ∧
    ‖Cancellation.H (gd (34/25) 16)‖ ≤ δ ∧
    (∀ n : ℕ, n < 24 → δ < ‖Cancellation.H (gd 1 n)‖) ∧
    ‖Cancellation.H (gd 1 24)‖ ≤ δ := by
  exact ⟨⟨problem, rfl, rfl, rfl, rfl, exists_run, trajectory⟩, gd_counts⟩

end PPM
