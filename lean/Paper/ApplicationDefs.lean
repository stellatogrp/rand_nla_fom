import Paper.ApplicationPrimitives

/-! Reviewed notation for the first-order applications of General_inexactness.tex. -/
namespace Paper
open Applications.Proximal GeneralInexactness.Inner OuterConvergence
open Real Set Asymptotics
open scoped InnerProductSpace Topology
noncomputable section

/-- `eq:optimal-sigma`. The equation uses the first branch of the warm-start constant. -/
def OptimalSigmaEquation (χ C σ : ℝ) : Prop :=
  1/σ = 1 + 2*(1-σ^2)/(1+2*σ) + χ + log ((1+σ)^2*(1+2*σ)^2*C/σ^2)

/-- `eq:deterministic-total`. The cold solve rounds up to a whole number of strides.
Here β is the cold-start ratio, i the clipped squared residual, and f the squared tolerance. -/
def deterministicWorkBudget (s : ℕ) (rate D β i f k : ℝ) : ℝ :=
  (s:ℝ)*⌈max (log β) 0/(s*rate)⌉₊ + k*(s+log D/rate) + log (i/f)/rate

/-- `prop:optimal-sigma-gradient-descent-inside-ppm`, item 2. Here `d` is the
initial distance to the solution set, `a` is the fixed cold-start numerator, and `R`
is the initial squared residual. The expected and deterministic bounds use the two
listed values of χ. The last clause subtracts the leading term from the work bound
after substituting the quadratic outer bound, before taking its one-sided asymptotic. -/
def ProximalWork (γ α C d : ℝ) (s : ℕ) : Prop :=
  let rate := log (1/α)
  ∀ χ ∈ ({(s:ℝ)*rate/(1-α^s), (s:ℝ)*rate} : Set ℝ),
    let g := leadingCost χ C
    let coefficient σ := d^2/(γ^2*rate)*g σ
    (∃ σ ∈ Ioo 0 ((sqrt 13-1)/4), OptimalSigmaEquation χ C σ ∧
      (∀ t ∈ Ioo 0 ((sqrt 13-1)/4), OptimalSigmaEquation χ C t → t = σ) ∧
      σ < 1/(3/2+χ+log C) ∧ 1/(3/2+χ+log C) ≤ 1/(3/2+(s:ℝ)*rate+log C) ∧
      (∀ t ∈ Ioo 0 1, t ≠ σ → g σ < g t) ∧
      (0 < d → ∀ t ∈ Ioo 0 1, t ≠ σ → coefficient σ < coefficient t)) ∧
    ∀ σ ∈ Ioo 0 1, ∀ a ≥ 0, ∀ R ≥ 0,
      let floor := fun δ : ℝ => γ^2*δ^2
      let initial δ := max R (floor δ)
      let k δ := (1+σ)/(1-σ)*d^2/floor δ
      let D := (1+σ)^2*C*warmFactorSq σ/σ^2
      ((fun δ => workBudget (χ/rate) rate D (a/initial δ) (initial δ) (floor δ) (k δ)
        - coefficient σ/δ^2) =O[𝓝[>] 0] (fun δ : ℝ => log (1/δ))) ∧
      (0 < s → χ = s*rate →
        (fun δ => deterministicWorkBudget s rate D (a/initial δ) (initial δ) (floor δ) (k δ)
          - coefficient σ/δ^2) =O[𝓝[>] 0] (fun δ : ℝ => log (1/δ)))

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- `eq:davis-yin-operators`. Multiplication of a set-valued operator by τ. -/
def scaledGraph (τ : ℝ) (A : H → Set H) (x : H) : Set H := (τ • ·) '' A x

/-- `eq:fully-inexact-admm-residuals`, `eq:admm-test-quantities`.
The variables a and b stand for the subgradients divided by c, and r = √ρ. The
reduced graph value is (d,s), with second component zero for ρ=0. The next three
equations give the lifted residual, the projected displacement, and the auxiliary
update. The zero-ρ condition records the algorithm's exact second solve. -/
def ADMMTests {X Y : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [CompleteSpace X]
    [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [CompleteSpace Y]
    (f : Applications.ADMM.Objective X) (g : Applications.ADMM.Objective Y)
    (E : X →L[ℝ] Y) (c r : ℝ) : Prop :=
  ∀ (x a t : X) (z b w : Y), a ∈ f.slope c x → b ∈ g.slope c z →
    let d := E x-z
    let q := a+E.adjoint b-E.adjoint d
    let s := r⁻¹ • q
    let rf := a+E.adjoint (E x-w)+r^2 • (x-t)
    let rg := z+b-2 • E x+w
    (r = 0 → ∃ ℓ, E.adjoint ℓ = a ∧ b = d-ℓ) →
    Applications.ADMM.Lift E.adjoint E (f.slope c) (g.slope c) r x z (z-b) d s ∧
      d+(E x-b)-w = -rg ∧ s+r • x-r • t = r⁻¹ • (rf+E.adjoint rg) ∧
      E x-b-w = -d-rg ∧ t-(r^2)⁻¹ • q = (if r=0 then t else x-(r^2)⁻¹ • (rf+E.adjoint rg)) ∧
      (∀ p zold, w = zold-c⁻¹ • p → c • (z-(w-d)) = p+c • (E x-zold)) ∧
      ∀ δ ≥ 0, ‖d‖^2+‖s‖^2 ≤ δ^2 →
        ‖E x-z‖ ≤ δ ∧ ‖c • a+E.adjoint (c • b)‖ ≤ c*δ*(‖E‖+r)

end
end Paper
