# Deterministic PPM verification

The eleven numbered results in [the note](../../tex/ppm.tex) appear in order in [Challenge.lean](Challenge.lean). [Solution.lean](Solution.lean) proves the same declarations independently. Both use [Defs.lean](Defs.lean) and the [quadratic data and GD recurrences](CancellationDefs.lean). The [operator results](../PROOF_LEDGER.md) have separate declarations and a separate audit.

## Statement review

- **Problem and proximal map.** The Euclidean domain is a finite-dimensional real inner product space. `Problem` supplies a convex function, its gradient, a positive Lipschitz bound, a minimizer and a positive proximal parameter. `Problem.prox_iff` proves the minimizer characterization, including existence and uniqueness. `Problem.gradient_φ` identifies the gradient of the scaled subproblem with the tested residual. GD uses step $2/(2+\gamma L)$. Accelerated GD resets the previous iterate at each center.
- **Algorithm 1.** The assignment $w_{-1}=x_0$ gives `Follows.init`. At center $x_k$, `N` takes the least passing index starting at zero. Each failed check costs one step. An exit is accepted only when the gradient norm strictly exceeds $\delta$, so a tie is terminal. `Follows.advance` updates the center and reuses the candidate. `Follows.output` assigns the returned candidate to $x_{K+1}$.
- **Theorem 1.1.** The sum holds for every reached prefix. The best objective gap uses the finite minimum for $K>0$. Termination requires that every reached solve exits. The count is strictly below the unrounded bound for a positive count.
- **Theorem 2.1.** The common $C_0,\alpha$ apply at all reached centers. Proposition 2.3 proves a least passing check exists, so the fallback in `N` cannot certify an exit. The first solve uses the ceiling. The range $0,\ldots,K_\delta$ includes the terminal solve exactly once, also when $K_\delta=0$. The paper and the public Lean statement use the same maximum of squares and $\log\max\{1,t\}$. The proofs `passes_iff`, `Run.β_eq`, `Run.radiusSq_eq` and `Run.logPlus_β` convert the tests and bounds to the implementation with slope $\gamma\nabla f$ and tolerance $\gamma\delta$, including zero residual.
- **Example 2.1.** In $\mathbb R^2$, `H` applies the diagonal matrix with entries $m=(9-4\sqrt{2})/8$ and $1$. The shared definitions fix $x_0=(1,8)$, $\gamma=(6+2\sqrt{2})/7$, $\sigma=3/4$ and $\delta=10^{-6}$. A GD run exists. In every such run the first three solves accept the same candidate, and the next inner step gives zero. The proof checks the exact squared norms behind the four rounded ratios. Caching warm starts gives $1+\sum_{k=0}^3 N_k=3$ gradient evaluations. For GD on $f$, `gd t n` is the point after $n$ updates, so testing it costs $n+1$ evaluations including the initial gradient. Every positive constant step fails through $n=15$, and $t=34/25$ first succeeds at $n=16$. For $t=1/L=1$ the first success is at $n=24$.

## Checked targets

Each row reports **P** for `propext`, **C** for `Classical.choice` and **Q** for `Quot.sound`. In the dependency column, `Problem` and `Run` are under `PPM`, `Proximal` is `Applications.Proximal`, and `Inner` is `GeneralInexactness.Inner`. The audit below emits all direct constants and their defining modules.

| LaTeX label | Lean declaration | Local and library results | Axioms | Status |
| --- | --- | --- | --- | --- |
| `lem:exact-inexact-graph-pair-inequalities` | `PPM.exact_inexact_graph_pair_inequalities` | [Geometry](Geometry.lean) · `Problem.components`, `Problem.prox_eq`, `Problem.graph`, `Problem.firm`, `Applications.PaperSpecializations.prox_point`, `Proximal.gradient_bounds`, `OuterConvergence.Firm.components` | P, C, Q | Checked locally |
| `lem:exact-graph-pair-relative-error-inequalities` | `PPM.exact_graph_pair_relative_error_inequalities` | [Geometry](Geometry.lean) · `Problem.relative`, `Problem.distance`, `OuterConvergence.Accepted.bounds`, `OuterConvergence.Firm.residual_le`, `Metric.le_infDist` | P, C, Q | Checked locally |
| `lem:one-step-decrease-inequality` | `PPM.one_step_decrease_inequality` | [Outer](Outer.lean) · `Problem.decrease`, `gap_expansion`, `relative_penalty`, `Proximal.models_of_convex_lipschitz_gradient`, `norm_sub_sq_real`, `pow_le_pow_left₀` | P, C, Q | Checked locally |
| `thm:convergence-guarantee` | `PPM.convergence_guarantee` | [Outer](Outer.lean) · `Run.energy`, `Run.termination`, `Problem.decrease`, `OuterConvergence.le_infDist_sq`, `OuterConvergence.stopping_floor`, `Finset.sum_range_sub'`, `Finset.exists_le_of_sum_le`, `Finset.inf'_le_iff`, `Nat.find_min` | P, C, Q | Checked locally |
| `prop:gd-inner-work-analysis` | `PPM.gd_inner_work_analysis` | [Gradient](Gradient.lean) · `And.right`, `Problem.gd`, `Problem.prox_eq`, `Problem.components`, `Proximal.gradient_bounds`, `Proximal.gd_step`, `norm_add_le` | P, C, Q | Checked locally |
| `prop:agd-inner-work-analysis` | `PPM.agd_inner_work_analysis` | [Gradient](Gradient.lean) · `Problem.agd`, `Problem.prox_eq`, `Proximal.accelerated_ppm`, `Proximal.accelerated_from_models`, `Proximal.acceleration_coordinates`, `Proximal.accelerated_step`, `Proximal.accelerated_objective`, `Proximal.accelerated_residual` | P, C, Q | Checked locally |
| `lem:warm-start-bounds` | `PPM.warm_start_bounds` | [Geometry](Geometry.lean) · `Problem.warm`, `Problem.relative`, `Problem.components`, `OuterConvergence.Firm.residual_le`, `norm_sub_norm_le` | P, C, Q | Checked locally |
| `prop:deterministic-per-step` | `PPM.deterministic_per_step` | [Inner](Inner.lean) · `Run.per_step`, `Run.logPlus_β`, `Run.β_eq`, `Run.radiusSq_eq`, `Problem.firm`, `Problem.graph`, `Inner.deterministic_graph_stopping`, `Nat.find_spec`, `Nat.find_min'`, `Nat.ceil_lt_add_one` | P, C, Q | Checked locally |
| `lem:beta-bound` | `PPM.beta_bound` | [Inner](Inner.lean) · `Run.beta_bound`, `Run.radiusSq_eq`, `Problem.firm`, `Problem.graph`, `OuterConvergence.Accepted.relaxed_drift`, `Inner.warm_beta`, `pow_le_pow_left₀` | P, C, Q | Checked locally |
| `thm:deterministic-total` | `PPM.deterministic_total` | [Solution](Solution.lean) and [Inner](Inner.lean) · `PPM.deterministic_per_step`, `Run.termination`, `Run.total`, `Run.logPlus_β`, `Run.radiusSq_eq`, `mul_pow`, `Problem.firm`, `Problem.graph`, `Inner.relaxed_rule`, `Inner.deterministic_total`, `Inner.sum_solveBudget` | P, C, Q | Checked locally |
| `ex:gd-cancellation` | `PPM.gd_cancellation` | [Quadratic](CancellationProblem.lean), [run](GDPath.lean), [checks](CancellationSteps.lean), [trajectory](Cancellation.lean) and [GD](CancellationGD.lean) · `PPM.Cancellation.problem`, `PPM.gdRun_follows`, `PPM.Cancellation.exists_run`, `PPM.Cancellation.checks`, `PPM.Cancellation.trajectory`, `PPM.Cancellation.gd_counts`, `Nat.find_min'`, `Nat.find_spec`, `Real.sq_sqrt`, `PiLp.norm_apply_le`, `EuclideanSpace.real_norm_sq_eq`, `pow_le_pow_of_le_one`, `pow_le_pow_left₀` | P, C, Q | Checked locally |

## Local checks on December 16, 2026

Run from `formal/`, which points to `lean/`.

```sh
lake build +PPM.Solution +PPM.Challenge
lake env lean --run AxiomAudit.lean PPM/comparator.json
lake env leanchecker -v PPM.Defs PPM.Geometry PPM.Outer PPM.Gradient PPM.Inner PPM.CancellationDefs PPM.CancellationProblem PPM.CancellationSteps PPM.CancellationGD PPM.GDPath PPM.Cancellation PPM.Solution
```

All three commands exited 0. The audit returned `{"passed":true,"record":"summary","targets":11}`. It checked the elaborated signatures, shared constant origins, transitive axioms and the absence of the challenge from the solution import graph. Only the challenge contains the eleven intentional `sorry` placeholders. The eleven labels, section order, source headers and configured names also matched. The kernel replay covered all twelve implementation modules including the shared definitions and solution.

The [Python implementation](../../code/numerical_experiments/ppm.py) returned the initial $1/12$ with zero inner steps in the [TODO example](../../TODO.md). Zero initial residual and equality at the gradient tolerance also gave zero steps. For $f(w)=32w^2$, $L=258$, $x_0=\gamma=1$ and $\sigma=\delta=1/2$, the two solves took eight and two steps. Both counts contribute to (10).

The [stationarity experiment](../../code/experiments/ppm_stationarity.py) reproduced the four inner counts $(1,0,0,1)$ and the gradient counts $3,17,25$ for the cancellation example. The floating-point run returned a final PPM gradient norm of approximately $4.44\times10^{-16}$. The proof uses exact real arithmetic.

**Pending.** A coauthor still needs to review the statements and definitions. The pinned Lake on macOS rejected `lake comparator --config PPM/comparator.json --json` with exit code 1 and `unknown long option '--config'`. It produced no JSON verdict. Sandboxed replay requires the [group guide](https://github.com/stellatogrp/paper-writing/blob/main/references/lean-proofs.md) environment with a compatible Comparator, a fresh Linux checkout and Bubblewrap. The local audit and kernel replay are separate checks.

## Checked revision

Base commit `2bb238f50a61a258b4b948238835c81feec0dcd7`, Lean 4.32.0 and mathlib `81a5d257c8e410db227a6665ed08f64fea08e997`. The imported operator sources are unchanged from that commit. The manuscript hash includes the color markup. Review the text with deletions omitted.

The manuscript comparison for this update covered Example 2.1. The ten earlier Lean headers are unchanged from the review of manuscript SHA-256 `96358b9f913f5fd59cd1ac046634e276a9c4397c54a9ac0c2d9bcefe04450b4a`. Other edits to those sections since that review still need a fresh comparison.

| File relative to the repository | SHA-256 |
| --- | --- |
| `tex/ppm.tex` | `88f65b23679cf852d7c6dd5a8c1b3adf90504e7dc0b8e006654f7e17b2d761d1` |
| `tex/definitions.tex` | `adc6efabcd334a0191598f6c37b888ce37816c81cc722c3989494c62317abd90` |
| `tex/bibliography.bib` | `1c660691e9999c6b95212afbd66c6ef564a3aedc0adcf6eb48dada054860fcd7` |
| `lean/PPM/Cancellation.lean` | `16950aa913cc2497d21fb76b66fdaef4a0f251979530d220ebef0b93f96ff2fe` |
| `lean/PPM/CancellationDefs.lean` | `30b5b9dee9a2e788a30aabc1c188302f5d57eeb36c5fb7d65d064d829a067540` |
| `lean/PPM/CancellationGD.lean` | `867fdf90fb465eaa304a3db96f4802a1358fd6bc914c620c4af334c3fc388490` |
| `lean/PPM/CancellationProblem.lean` | `6d88ccff643709571c030f66fdeebea8b9dac30504b6e219ddd6a6e8af7d604e` |
| `lean/PPM/CancellationSteps.lean` | `2a89dacc5f305c9650b7744a826d4946940f6841e10cfa9ca240657864adabbd` |
| `lean/PPM/Challenge.lean` | `f56fdc88e8e9de0c1cf7819df634a6949e65da721db633b9af3235c16a5c0c0c` |
| `lean/PPM/Defs.lean` | `c3e3c12f7769670ae9251cfcc806d9bd7186f6fa1eb6de7c6a87a4663cb9400d` |
| `lean/PPM/GDPath.lean` | `092123d33cbcc597d8bd9e3b17d1e58ef26fc6eddc398c2b724e60543ca18110` |
| `lean/PPM/Geometry.lean` | `ff9c1701b137bc0b2c556e9c40c0086eaf7291e16c2ea457dbf35975e0da0527` |
| `lean/PPM/Gradient.lean` | `ab19887782d92c05db405e98f80d8a09f96dfd5bad24c72502adb21cea07e4db` |
| `lean/PPM/Inner.lean` | `1c8c5bf8a18c66dbfe270bb758ecea5af83d104a2203d24902c1aa75f35bcd70` |
| `lean/PPM/Outer.lean` | `1d4e2607760c78cc1aa8752d63dbf54b47bdfc0a73223e9aa29f774bf6bd5436` |
| `lean/PPM/Solution.lean` | `11af9c4cb8cfbbd49f3f453945feb573860bf141fc568e2b7cac096ce674cf7b` |
| `lean/PPM/comparator.json` | `170c489715f7f3f4262bf202c73bf031cfec2d6338592ac956b88831499fb251` |
| `lean/lean-toolchain` | `2773c517aa90b66ea8a2c52bddddf84393157797f8341be0df45294fff7fd32e` |
| `lean/lakefile.toml` | `2ef73fe2111e46702d794338d72b0708c1cf368aa68a491c7cb3c377f55e9148` |
| `lean/lake-manifest.json` | `797c76bc4f4c4af52b78cdd6f068fb1acafafcfe1788635db9d2172b757f5b98` |
| `lean/AxiomAudit.lean` | `6cc29896809bb896ab4975c6e378e4319c375b42af19e67edb5d8edc213b3a18` |
| `code/experiments/ppm_stationarity.py` | `0b3d930d528dade99bfa3fb873264c08a01055323d7a2ed3576af90b75e1c047` |
| `code/numerical_experiments/ppm.py` | `d20996457f48869efb92d7136656670c68f0d9cb2ac2e2ada4e08338e3960c37` |
