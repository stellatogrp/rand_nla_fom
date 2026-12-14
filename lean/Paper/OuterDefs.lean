import Mathlib

/-! Reviewed graph and algorithm definitions for §§2–3. -/
namespace Paper
open scoped InnerProductSpace
variable {D H : Type*} [NormedAddCommGroup D] [InnerProductSpace ℝ D]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- `assumption:well-defined-b-operator`. A monotone graph is maximal when it contains
all pairs monotonically related to it. -/
def MaximalMonotone (B : D → Set D) : Prop :=
  (∀ ⦃x y u v⦄, u ∈ B x → v ∈ B y → 0 ≤ ⟪x-y,u-v⟫_ℝ) ∧
  ∀ x u, (∀ y v, v ∈ B y → 0 ≤ ⟪x-y,u-v⟫_ℝ) → u ∈ B x

/-- `lem:B-properties`. The zero set of the operator. -/
def zeros (B : D → Set D) := {w | 0 ∈ B w}

/-- `def:b-definition`. The reduced graph in adjoint coordinates. -/
def reducedOperator [CompleteSpace D] [CompleteSpace H] (C : D →L[ℝ] H) (A : H → Set H)
    (y : D) : Set D := {z | ∃ u, C.adjoint u = y ∧ C z ∈ A u}

/-- `lem:B-properties`. The graph of the resolvent, including the stepsize. -/
def Resolves (B : D → Set D) (γ : ℝ) (w y : D) : Prop := ∃ z ∈ B y, w = y+γ • z

/-- `eq:resolvent-identity-y`. The value selected from the resolvent graph.
Under the paper's hypotheses the value exists uniquely at every input. -/
noncomputable def resolvent (B : D → Set D) (γ : ℝ) (w : D) : D := by
  classical exact if h : ∃ y, Resolves B γ w y then h.choose else w

/-- `lem:exact-inexact-graph-pair-inequalities`. Firm nonexpansiveness in the real Hilbert norm. -/
def FirmlyNonexpansive (J : D → D) : Prop := ∀ x y, ‖J x-J y‖^2 ≤ ⟪J x-J y,x-y⟫_ℝ

/-- `alg:stopping-time-algorithm`. The j-th pair at outer index k is checked after
j strides. Entries after an exit or at an unreached index can be extended arbitrarily. -/
structure OuterTrials (D H : Type*) where
  w : ℕ → D
  u : ℕ → ℕ → H
  z : ℕ → ℕ → D

namespace OuterTrials
variable [CompleteSpace D] [CompleteSpace H] (p : OuterTrials D H)
  (C : D →L[ℝ] H) (γ σ δ : ℝ)

/-- `alg:stopping-time-algorithm`, lines 4–7. Either test ends the inner loop. -/
def passes (k j : ℕ) : Prop := ‖p.z k j‖ ≤ δ ∨
  ‖γ • p.z k j+C.adjoint (p.u k j)-p.w k‖ ≤ σ*‖C.adjoint (p.u k j)-p.w k‖

def returns (k : ℕ) : Prop := ∃ j, p.passes C γ σ δ k j

/-- The first passing check, used for the outer slope only when `returns` holds. -/
noncomputable def check (k : ℕ) : ℕ := by
  classical exact if h : p.returns C γ σ δ k then Nat.find h else 0

noncomputable def slope (k : ℕ) := p.z k (p.check C γ σ δ k)

def accepted (k : ℕ) : Prop := p.returns C γ σ δ k ∧ δ < ‖p.slope C γ σ δ k‖

def reached (k : ℕ) : Prop := ∀ i < k, p.accepted C γ σ δ i

/-- `alg:stopping-time-algorithm`. Graph feasibility and the prescribed update at
reached nonterminal indices. Inner-loop termination is a separate property. -/
def follows (A : H → Set H) : Prop :=
  (∀ k, p.reached C γ σ δ k → ∀ j, C (p.z k j) ∈ A (p.u k j)) ∧
  ∀ k, p.reached C γ σ δ k → p.accepted C γ σ δ k → p.w (k+1) = p.w k-γ • p.slope C γ σ δ k

end OuterTrials
end Paper
