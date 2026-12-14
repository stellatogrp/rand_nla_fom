import Paper.InnerDefs

namespace Paper.InnerPath
open Finset
variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- `lem:check-frequency-s-star`. Each solve incurs one outer cost and one
initial test, followed by one test per completed block of s inner iterations. -/
noncomputable def cost (x : InnerPath H) (p : InnerParams) (τ init outer inner test : ℝ) :=
  init + ∑ k ∈ range (x.Kδ p.σ τ+1),
    (outer + inner*((p.s : ℝ)*x.blocks p.σ τ k) + test*(1+(x.blocks p.σ τ k:ℝ)))

end Paper.InnerPath
