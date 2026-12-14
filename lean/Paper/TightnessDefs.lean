import Paper.OuterDefs
import Paper.InnerDefs

/-! The data in the two examples of Appendix A. -/
namespace Paper
open Finset
noncomputable section

/-- `alg:stopping-time-algorithm` with C = I and γ = 1. The second index is the
number of individual inner iterations, including the initial check at zero. -/
structure TrialSequence (E : Type*) where
  w : ℕ → E
  y : ℕ → ℕ → E
  z : ℕ → ℕ → E

namespace TrialSequence
variable {E : Type*} [NormedAddCommGroup E] (p : TrialSequence E)

/-- `assumption:inner-work-contraction` with C₀ = 1 for a deterministic solver. -/
def contracts (α : ℝ) : Prop :=
  ∀ k l, ‖p.z k l + p.y k l - p.w k‖^2 ≤ α^l * ‖p.z k 0 + p.y k 0 - p.w k‖^2

/-- `alg:stopping-time-algorithm`. At the first passing check, test the slope
before the relative error. The counts n are in blocks of s iterations. -/
def stopsAt (σ δ : ℝ) (s K : ℕ) (n : ℕ → ℕ) : Prop :=
  (∀ k ≤ K, IsLeast {j : ℕ | ‖p.z k (s*j)‖ ≤ δ ∨
    ‖p.z k (s*j) + p.y k (s*j) - p.w k‖ ≤ σ * ‖p.y k (s*j) - p.w k‖} (n k)) ∧
  (∀ k < K, δ < ‖p.z k (s*n k)‖ ∧ p.w (k+1) = p.w k - p.z k (s*n k) ∧
    p.y (k+1) 0 = p.y k (s*n k) ∧ p.z (k+1) 0 = p.z k (s*n k)) ∧
  ‖p.z K (s*n K)‖ ≤ δ

/-- `eq:total-inner-work-bound`. The clipped squared residual r₀² in the cold solve. -/
def initialResidualSq (J : E → E) (δ : ℝ) := max (‖p.w 0 - J (p.w 0)‖^2) (δ^2)

/-- `thm:stopping-time-concentration`. The initial ratio β₀ when C₀ = γ = 1. -/
def initialRatio (J : E → E) (σ δ : ℝ) :=
  ((1+σ)/σ)^2 * ‖p.z 0 0 + p.y 0 0 - p.w 0‖^2 / p.initialResidualSq J δ

/-- `alg:stopping-time-algorithm`. Sample the individual steps at the stride of Section 4. -/
def atStride (s : ℕ) : InnerPath E :=
  ⟨p.w, fun k j => p.y k (s*j), fun k j => p.z k (s*j)⟩

end TrialSequence

/-- `prop:quadratic-accuracy-lower-bound`. The orthonormal coordinates (1,i)
identify the real Hilbert space ℂ isometrically with the paper's Euclidean plane. -/
abbrev planeCoordinates : ℂ ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin 2) := Complex.orthonormalBasisOneI.repr

end
end Paper
