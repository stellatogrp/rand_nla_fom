# General inexactness

Read the labeled statements in [Challenge.lean](Challenge.lean), their shared [definitions](Paper/Defs.lean), and the independent [proofs](Solution.lean). The [proof ledger](PROOF_LEDGER.md) maps each result to the manuscript and records the verification status. Both `formal/` and `lean/` point to this Lake project.

From this directory, build and audit the pinned project with

```sh
lake exe cache get
lake build
lake build +Challenge
lake env lean --run AxiomAudit.lean comparator.json
```

| Paper section | Proofs |
| --- | --- |
| Outer convergence | [Reduced operator and certificates](OuterConvergence/Resolvent.lean), [Minty's theorem](OuterConvergence/Minty.lean), [rates and stopping counts](OuterConvergence/Rates.lean), [relaxation and first return](OuterConvergence/Relaxation.lean) |
| Inner analysis | [Conditional stopping](InnerAnalysis/Conditional.lean), [sharp warm starts](InnerAnalysis/WarmSharp.lean), [deterministic work](InnerAnalysis/Deterministic.lean), [expected work](InnerAnalysis/Expected.lean), [concentration](InnerAnalysis/WorkConcentration.lean), [stride selection](InnerAnalysis/CheckFrequency.lean), [tightness examples](InnerAnalysis/Tightness.lean) |
| Applications | [GD and accelerated PPM](Applications/FirstOrder.lean), [optimal inexactness](Applications/Proximal.lean), [Douglas–Rachford and Davis–Yin](Applications/Splitting.lean), [ADMM](Applications/ADMMProx.lean), [SDP](Applications/SDP.lean), [OSQP](Applications/OSQPGeometry.lean), [GMRES](Applications/GMRES.lean) |

The outer proofs use `d = γ • z`. The inner proofs use `τ = γδ` and count blocks of `s` inner iterations. Total work includes the terminal solve.

## Qualifications to the manuscript

- The outer count is strictly below the unrounded energy budget when positive. It can equal the floor. The logarithmic bound uses a ceiling clipped at zero. The power bound also covers zero initial distance or contraction factor. One scalar projection verifies both rounding issues. [Rates](OuterConvergence/Rates.lean)
- Primal attainment alone does not give ADMM a KKT multiplier. The zero-set result uses primal-dual existence. A closed convex scalar example separates the two conditions. [ADMM zeros and counterexample](Applications/ADMMResolvent.lean)
- A Davis–Yin reduced graph point has *some* valid lift. A prescribed triple with the same projection can fail the lifted inclusion. [Graph equivalences and counterexample](Applications/Splitting.lean)
- The logarithmic GD parameter formula uses `L > 0`. At `L = 0` a single gradient step solves the subproblem. [First-order proofs](Applications/FirstOrder.lean)
- In the scalar logarithmic example, the ceiling gives an additive gap bounded uniformly in δ. In the randomized sharpness example, the mean approaches the stated bound as the initial residual approaches the strict threshold. [Quadratic example](InnerAnalysis/Tightness.lean) · [Randomized example](InnerAnalysis/SharpChecks.lean)
