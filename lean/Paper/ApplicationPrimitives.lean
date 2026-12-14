import Mathlib

/-! Shared definitions used in the statements of the first-order applications. -/

namespace OuterConvergence
open scoped InnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
/-- `lem:B-properties`. Monotonicity, maximality and the resolvent graph. -/
def MonotoneGraph (B : E → Set E) : Prop :=
  ∀ ⦃x y u v⦄, u ∈ B x → v ∈ B y → 0 ≤ ⟪x - y, u - v⟫_ℝ

/-- A monotone graph contains every pair monotonically related to it. -/
def MaximalMonotoneGraph (B : E → Set E) : Prop :=
  MonotoneGraph B ∧ ∀ x u, (∀ y v, v ∈ B y → 0 ≤ ⟪x - y, u - v⟫_ℝ) → u ∈ B x

def Resolves (B : E → Set E) (γ : ℝ) (x y : E) : Prop :=
  ∃ z ∈ B y, x = y + γ • z
end OuterConvergence

namespace GeneralInexactness.Inner
/-- `eq:warm-start-constant`. The polynomial comparisons select the three branches of G². -/
noncomputable def warmFactorSq (σ : ℝ) : ℝ :=
  if 2*σ ≤ 3-4*σ^2 then (1+2*σ)^2
  else if 2*σ*(1-σ) ≤ 3-4*σ^2 then 12*(1-σ^2)/(3-4*σ^2)
  else ((2*σ-1)/(1-σ))^2
end GeneralInexactness.Inner

namespace GeneralInexactness.Inner
open Real
noncomputable section
/-- `eq:total-inner-work-bound`. Single-solve and total-work allowances. -/
def solveBudget (c rate β : ℝ) := c + max (log β) 0 / rate
def workBudget (c rate D cold initial floor k : ℝ) :=
  solveBudget c rate cold + k*(c + log D/rate) + log (initial/floor)/rate
end
end GeneralInexactness.Inner

namespace Applications.Proximal
open Real GeneralInexactness.Inner
noncomputable section
/-- `eq:optimal-sigma`. The coefficient minimized over σ. -/
def leadingCost (χ C x : ℝ) :=
  (1+x)/(1-x) * (χ + log ((1+x)^2 * C * warmFactorSq x / x^2))
end
end Applications.Proximal

namespace Applications.ConvexProx
open scoped InnerProductSpace
variable {X : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
/-- `prop:admm`. Subgradient of an objective on its effective domain. -/
def subgradient (S : Set X) (f : X → ℝ) (x : X) : Set X :=
  {a | x ∈ S ∧ ∀ y ∈ S, ⟪a,y-x⟫_ℝ ≤ f y - f x}
end Applications.ConvexProx

namespace Applications.ADMM
/-- `prop:admm`. A proper closed convex objective given on its effective domain. -/
structure Objective (X : Type*) [NormedAddCommGroup X] [NormedSpace ℝ X] where
  dom : Set X
  val : X → ℝ
  proper : dom.Nonempty
  convex : ConvexOn ℝ dom val
  closed : IsClosed {p : X × ℝ | p.1 ∈ dom ∧ val p.1 ≤ p.2}
end Applications.ADMM

namespace Applications.ADMM
open Applications.ConvexProx
variable {X : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
/-- `eq:fully-inexact-admm-residuals`. The graph slope divided by c. -/
def Objective.slope (f : Objective X) (c : ℝ) (x : X) : Set X :=
  {a | c • a ∈ subgradient f.dom f.val x}
end Applications.ADMM

namespace Applications.ADMM
variable {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
  [NormedAddCommGroup Y] [NormedSpace ℝ Y]
variable (T : Y →L[ℝ] X) (E : X → Y) (A : X → Set X) (B : Y → Set Y)
/--  `prop:admm`. The three rows of the lifted graph. -/
def Lift (r : ℝ) (x : X) (z v d : Y) (s : X) : Prop :=
  ∃ a ∈ A x, ∃ b ∈ B z, T d + r • s = a + T z - T v ∧
    -d = -E x + b + v ∧ d = E x - z
end Applications.ADMM

namespace Applications.ADMM
open WithLp
variable {X Y : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
variable (E : X →L[ℝ] Y) (T : Y →L[ℝ] X) (A : X → Set X) (B : Y → Set Y)
/-- `prop:admm`. The projected graphs for positive and zero regularization. -/
def Reduced (r : ℝ) (p ζ : WithLp 2 (Y × X)) : Prop :=
  ∃ x z v, p = toLp 2 (E x-z+v, r • x) ∧ Lift T E A B r x z v ζ.fst ζ.snd

def ReducedZero (p d : Y) : Prop :=
  ∃ x z v, p = E x-z+v ∧ Lift T E A B 0 x z v d 0
end Applications.ADMM

namespace Applications.ADMM
open WithLp
variable {X Y : Type*}
/-- `prop:admm`. Product Hilbert space of the lifted variables. -/
abbrev Triple (X Y : Type*) := WithLp 2 (X × WithLp 2 (Y × Y))
abbrev triple (x : X) (z v : Y) : Triple X Y := toLp 2 (x,toLp 2 (z,v))
end Applications.ADMM

namespace Applications.ADMM
variable {X Y : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
/-- `prop:admm`. The rows of the component operators plus their skew coupling. -/
def blockGraph (E : X →L[ℝ] Y) (T : Y →L[ℝ] X) (A : X → Set X) (B : Y → Set Y)
    (p z : Triple X Y) : Prop :=
  z.fst-(T p.snd.fst-T p.snd.snd) ∈ A p.fst ∧
  z.snd.fst-(-E p.fst+p.snd.snd) ∈ B p.snd.fst ∧
  z.snd.snd-(E p.fst-p.snd.fst) = 0
end Applications.ADMM

namespace Applications.Splitting
variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
variable (A B : H → Set H) (F : H → H) (θ : ℝ)
/-- `prop:davis-yin` and `alg:inexact-drs`. The three lifted rows and their projected graph. -/
def Lift (x y v ζ : H) : Prop :=
  ζ - y + v ∈ A x ∧ -ζ - F x + x - v ∈ B y ∧ ζ = θ • (x - y)

def Graph (p ζ : H) : Prop :=
  ∃ x y v, p = x - y + v ∧ Lift A B F θ x y v ζ
end Applications.Splitting
