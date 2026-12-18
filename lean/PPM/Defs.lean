import Mathlib

/-! Shared notation for the deterministic PPM note, `tex/ppm.tex`.
A finite-dimensional real inner product space is a coordinate-free Euclidean space. -/

namespace PPM
open scoped InnerProductSpace
noncomputable section

/-- Section 1, smooth convex minimization with a nonempty solution set.
The map g is ∇f and L is a positive upper bound on its Lipschitz constant. -/
structure Problem (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] where
  f : E → ℝ
  g : E → E
  L : ℝ
  γ : ℝ
  hL : 0 < L
  hγ : 0 < γ
  convex : ConvexOn ℝ Set.univ f
  grad : ∀ x, HasGradientAt f (g x) x
  lip : ∀ x y, ‖g x - g y‖ ≤ L * ‖x-y‖
  attained : ∃ u, ∀ y, f u ≤ f y

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

namespace Problem
variable (p : Problem E)

def minimizers := {u | ∀ y, p.f u ≤ p.f y}

/-- `eq:proximal-update`. The gradient of the scaled objective is e. -/
def φ (x w : E) := p.γ * p.f w + ‖w-x‖^2 / 2
def e (x w : E) := w + p.γ • p.g w - x

/-- The unique minimizer of φ. Existence and uniqueness are proved in Geometry. -/
def prox (x : E) : E := by
  classical
  exact if h : ∃ w, ∀ y, p.φ x w ≤ p.φ x y then h.choose else x

def R (x : E) := x - p.prox x

end Problem

/-- `lem:exact-inexact-graph-pair-inequalities`. -/
def FirmlyNonexpansive (T : E → E) :=
  ∀ x y, ‖T x - T y‖^2 ≤ ⟪T x - T y, x - y⟫_ℝ

/-- `lem:warm-start-bounds` and `eq:D-definition`. -/
def G (σ : ℝ) := (1+σ)/(1-σ)
def H (σ : ℝ) := 1/(1-σ)
def D (σ C₀ : ℝ) := (1+σ)^2*C₀*(G σ)^2/σ^2

/-- Section 2, before `prop:deterministic-per-step`. This also handles zero. -/
def logPlus (t : ℝ) := Real.log (max 1 t)

/-- `alg:inexact-ppm`. The center xₖ and candidate wₖ^ℓ at every possible check.
Only reached solves are constrained. Unused candidates may be extended by continuing
the deterministic inner iteration. -/
structure Run (p : Problem E) (σ δ : ℝ) where
  x : ℕ → E
  w : ℕ → ℕ → E

namespace Run
variable {p : Problem E} {σ δ : ℝ} (r : Run p σ δ)

def passes (k ℓ : ℕ) :=
  ‖p.g (r.w k ℓ)‖ ≤ δ ∨ ‖p.e (r.x k) (r.w k ℓ)‖ ≤ σ * ‖r.w k ℓ - r.x k‖

def exits (k : ℕ) := ∃ ℓ, r.passes k ℓ

/-- Number of inner steps. The fallback is used only off the domain of a finite solve. -/
def N (k : ℕ) : ℕ := by
  classical
  exact if h : r.exits k then Nat.find h else 0

def candidate (k : ℕ) := r.w k (r.N k)

/-- Priority goes to the terminal test, including at equality and at check zero. -/
def accepted (k : ℕ) := r.exits k ∧ δ < ‖p.g (r.candidate k)‖
def reached (k : ℕ) := ∀ i < k, r.accepted i
def terminal (k : ℕ) := r.reached k ∧ r.exits k ∧ ‖p.g (r.candidate k)‖ ≤ δ

/-- `alg:inexact-ppm`. The assignment w₋₁ = x₀ gives the initial candidate.
The final assignment records the returned point without accepting another update. -/
structure Follows : Prop where
  init : r.w 0 0 = r.x 0
  advance : ∀ k, r.reached k → r.accepted k →
    r.x (k+1) = r.x k - p.γ • p.g (r.candidate k) ∧ r.w (k+1) 0 = r.candidate k
  output : ∀ k, r.terminal k → r.x (k+1) = r.candidate k

/-- `assumption:inner-work-contraction` at one center. -/
def Contracts (C₀ α : ℝ) (k : ℕ) :=
  ∀ ℓ, ‖p.e (r.x k) (r.w k ℓ)‖^2 ≤ C₀ * α^ℓ * ‖p.e (r.x k) (r.w k 0)‖^2

/-- `prop:deterministic-per-step`. Clipping at γδ keeps the denominator positive. -/
def radiusSq (k : ℕ) := max (‖p.R (r.x k)‖^2) (p.γ^2*δ^2)
def β (C₀ : ℝ) (k : ℕ) :=
  (1+σ)^2*C₀*‖p.e (r.x k) (r.w k 0)‖^2 / (σ^2 * r.radiusSq k)

end Run
end
end PPM
