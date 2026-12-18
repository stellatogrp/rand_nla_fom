import PPM.Defs

/-! Data and iterates of `ex:gd-cancellation`. -/
namespace PPM.Cancellation
noncomputable section

abbrev V := EuclideanSpace ℝ (Fin 2)

def m : ℝ := (9 - 4 * Real.sqrt 2) / 8
def γ : ℝ := (6 + 2 * Real.sqrt 2) / 7
def σ : ℝ := 3/4
def δ : ℝ := 1/10^6
def x₀ : V := !₂[1, 8]
def f (x : V) : ℝ := (m * (x 0)^2 + (x 1)^2) / 2
def H (x : V) : V := !₂[m * x 0, x 1]

/-- A step of gradient descent on the original quadratic. -/
def gd (t : ℝ) : ℕ → V
  | 0 => x₀
  | n+1 => gd t n - t • H (gd t n)

/-- Gradient descent on the proximal objective in `alg:inexact-ppm`. -/
def usesGD {p : Problem V} (r : Run p σ δ) : Prop :=
  r.x 0 = x₀ ∧ r.Follows ∧ ∀ k, r.reached k → ∀ i,
    r.w k (i+1) = r.w k i - (2/(p.γ*p.L+2)) • p.e (r.x k) (r.w k i)

end
end PPM.Cancellation
