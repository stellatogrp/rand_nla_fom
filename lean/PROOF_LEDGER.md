# Proof ledger

For the eleven results in `tex/ppm.tex`, see the [deterministic PPM proof ledger](PPM/PROOF_LEDGER.md). The checks below concern the operator manuscript.

All 21 numbered lemmas, propositions, theorems and corollaries in the manuscript have a target below. The infinite-inner-loop example and the Douglas–Rachford specialization bring the total to 23. The challenge and solution declare the same names in separate modules.

## Checked revision

| Input | SHA-256 |
| --- | --- |
| Manuscript | `d7b547aa19457e3244f8ff7c7074154d62a2cfa7d452371255db1bc7e9e3892f` |
| Manuscript definitions | `b0cf9b7188b75665aec3d9c1829fda5c8645ed82970ae35cf8f2e73640b5d577` |
| Challenge | `456c037d03051f726b49db66cdab6c6ec813d431353c9c6cb7f71a2adf5403ee` |
| Solution | `98b307b9b09833cc233471f28c49cc1272fcd6cbe27fcb1fede7392996c41763` |
| Toolchain | `2773c517aa90b66ea8a2c52bddddf84393157797f8341be0df45294fff7fd32e` |
| Lake project | `a50a9ec79156bdcf6967f1560ccc6b5d4f596d34a026b325ea72aae7ea6492f1` |
| Dependency pins | `797c76bc4f4c4af52b78cdd6f068fb1acafafcfe1788635db9d2172b757f5b98` |
| Comparator configuration | `16db492a25209b09f06fc6166dc302ff751e89d2892b819c751c80579b389d1f` |
| Local audit | `6cc29896809bb896ab4975c6e378e4319c375b42af19e67edb5d8edc213b3a18` |
| All shared definitions | `0dc8682a10ec74e1b5917961ddba1f02370cf9df91ba9cd4cd2f8ba47c8713e2` |
| Section proof sources | `bf36e01993d6f1cb43beab7c67d2dda55460f73913e0e18ef742585afa74d7b9` |

For each directory digest, sort the files by their paths relative to `lean/`. Hash one UTF-8 line per file containing its SHA-256, two spaces, its relative path, and a line feed. The hashes identify the working tree based on `d36c065858d0e084fad1f8ac71066d7d1effcc26`. Lean is pinned to 4.32.0 and mathlib to `81a5d257c8e410db227a6665ed08f64fea08e997`.

## Verification

From `formal/` or `lean/`, run

```sh
lake build
lake build +Challenge
lake env leanchecker -v Solution
lake env lean --run AxiomAudit.lean comparator.json
```

All four commands exited 0. The audit matched all 23 elaborated signatures, checked the proofs’ transitive axioms, and confirmed the solution’s import closure excludes the challenge. Each target uses exactly `propext`, `Classical.choice`, and `Quot.sound` (denoted **P, C, Q** below). Only the review copy contains `sorry`. The audit emits a JSON line per target with every directly referenced constant, its module and its declaration kind. The table names the mathematical dependencies, grouped by Lean namespace.

The two outer corrections have author approval. Independent coauthor review of the full challenge is pending. Sandboxed Comparator replay is pending. On this macOS host the pinned Lake invocation `lake comparator --config comparator.json --json` exited 1 with `unknown long option '--config'`. This release does not provide the required Comparator command.

## Manuscript correspondence

The inner-work statements use the reduced slope d = γz, tolerance τ = γδ and an index counting blocks of s inner iterations. Total work includes the terminal solve. `InnerHistory` records measurability and finite second moments for the real conditional expectations. The proofs derive finite stopping counts and their integrability. Planar witnesses use ℂ as a real Hilbert space, with the explicit isometry `Paper.planeCoordinates`.

| Manuscript label | Lean declaration | Mathematical dependencies | Axioms | Status |
| --- | --- | --- | --- | --- |
| `lem:B-properties` | `Paper.reduced_operator_properties` | `OuterConvergence` · `reduced_maximal`, `reduced_resolves_iff`, `reduced_zeros`, `resolvent_unique`, `full_range_of_maximal`<br>`Paper` · `outer_resolves` | P, C, Q | Checked locally |
| `prop:certificate` | `Paper.terminal_certificate` | `OuterConvergence` · `terminal_certificate`, `full_range_of_maximal`<br>`Paper` · `outer_resolves` | P, C, Q | Checked locally |
| `lem:exact-inexact-graph-pair-inequalities` | `Paper.exact_inexact_graph_bounds` | `OuterConvergence` · `fixed_eq_zeros`, `graph_components`, `resolvent_monotonicity`, `resolvent_unique`<br>`Paper` · `outer_resolves`<br>`OuterConvergence.Accepted` · `bounds`<br>`OuterConvergence.Firm` · `residual_le_infDist`<br>`real_inner_self_eq_norm_sq` | P, C, Q | Checked locally |
| `lem:one-step-decrease-inequality` | `Paper.one_step_decrease` | `OuterConvergence` · `fixed_eq_zeros`, `graph_decrease`, `resolvent_monotonicity`, `resolvent_unique`<br>`Paper` · `outer_resolves`<br>`OuterConvergence.Accepted` · `bounds`, `decrease`<br>`real_inner_self_eq_norm_sq` | P, C, Q | Checked locally |
| `thm:convergence-guarantee` | `Paper.outer_convergence` | `OuterConvergence` · `best_certificate`, `fixed_eq_zeros`, `resolvent_monotonicity`, `stopping_floor`, `accepted_of_graph`<br>`Paper` · `outer_prefix`, `outer_resolves`<br>`OuterConvergence.Prefix` · `energy`<br>`Nat` · `find_spec`, `find_min` | P, C, Q | Checked locally |
| `cor:best-iterate-residual` | `Paper.best_iterate_residual` | `OuterConvergence` · `accepted_of_graph`, `best_update_little_o`, `fixed_eq_zeros`, `resolvent_monotonicity`, `full_range_of_maximal`<br>`Paper` · `outer_resolves` | P, C, Q | Checked locally |
| `ex:infinite-inner-loop` | `Paper.infinite_inner_loop` | `OuterConvergence` · `resolvent_monotonicity`, `resolvent_unique`<br>`Paper` · `outer_resolves`<br>`GeneralInexactness.Inner` · `failure_of_graph`, `relative_only_fixed_point`<br>`Real` · `sq_sqrt`<br>`tendsto_pow_atTop_nhds_zero_of_lt_one` | P, C, Q | Checked locally |
| `thm:error-bound-outer-convergence-guarantee` | `Paper.error_bound_outer_convergence` | `OuterConvergence` · `fixed_eq_zeros`, `resolvent_monotonicity`<br>`Paper` · `outer_convergence`, `outer_prefix`, `outer_resolves`<br>`OuterConvergence.Prefix` · `linear`, `stopping_log`, `stopping_power`<br>`Real` · `log_div`, `log_inv` | P, C, Q | Checked locally |
| `thm:stopping-time-concentration` | `Paper.stopping_time_concentration` | `GeneralInexactness.Inner` · `conditional_graph_tail`, `conditional_stride_work`, `graph_loop_returns`<br>`Paper.InnerProof` · `checks_integrable`, `firm`, `first_le`<br>`MeasureTheory` · `integral_condExp` | P, C, Q | Checked locally |
| `lem:warm-start-bounds` | `Paper.warm_start_bounds` | `Paper.InnerProof` · `firm`, `warm_bounds`<br>`GeneralInexactness.Inner` · `accepted_drift`, `warm_start_sharp`, `residual_drift_sharp`, `warm_continuous`, `warm_strictMono`, `warm_dominates_drift` | P, C, Q | Checked locally |
| `cor:beta-bound` | `Paper.beta_bound` | `Paper.InnerProof` · `beta_bound`, `firm`, `G_sq`<br>`GeneralInexactness.Inner` · `accepted_drift` | P, C, Q | Checked locally |
| `thm:total-inner-work-bound` | `Paper.total_inner_work_bound` | `Paper.InnerProof` · `admissible_one`, `expected_family`, `firm`, `ordinaryRule`<br>`GeneralInexactness.Inner` · `expected_total_work`, `total_work_isBigO` | P, C, Q | Checked locally |
| `thm:total-inner-work-concentration` | `Paper.total_inner_work_concentration` | `Paper.InnerProof` · `admissible_one`, `bound_concentration`, `firm`, `ordinaryRule`<br>`GeneralInexactness.Inner` · `total_work_concentration`, `conditional_work_mgf`<br>`InnerAnalysis` · `geometric_centered_mgf` | P, C, Q | Checked locally |
| `thm:deterministic-inner-work` | `Paper.deterministic_inner_work` | `Paper.InnerProof` · `admissible_one`, `bound_deterministic`, `firm`, `ordinaryRule`<br>`GeneralInexactness.Inner` · `deterministic_graph_stopping`, `deterministic_total` | P, C, Q | Checked locally |
| `prop:relaxed-inexact-ppm` | `Paper.relaxed_inexact_ppm` | `OuterConvergence` · `fixed_eq_zeros`, `relaxed_coefficient_pos`, `resolvent_monotonicity`, `terminal_certificate`<br>`GeneralInexactness.Inner` · `relaxed_rule`, `total_work_isBigO`<br>`OuterConvergence.Accepted` · `relaxed_decrease`<br>`Paper.InnerProof` · `bound_concentration`, `bound_deterministic`, `deterministic_accuracy`, `exit_certificate`, `expected_family`, `path_bounds`, `resolution`, `returns_ae` | P, C, Q | Checked locally |
| `lem:check-frequency-s-star` | `Paper.check_frequency_s_star` | `InnerAnalysis` · `check_cost_bound`, `optimal_integer_stride`, `stride_allowance`, `stride_cost`<br>`Paper.InnerProof` · `admissible_one`, `bound_expected`, `expected_cost_identity`, `firm`, `one_le_Dσ`, `ordinaryRule`<br>`MeasureTheory` · `integral_add`, `integral_const_mul`, `integral_div` | P, C, Q | Checked locally |
| `prop:optimal-sigma-gradient-descent-inside-ppm` | `Paper.proximal_gradient_descent` | `Applications.PaperSpecializations` · `prox_point`, `work`<br>`Applications.Proximal` · `gd_from_models`, `models_of_convex_lipschitz_gradient`, `leadingCost_optimum`<br>`GeneralInexactness.Inner` · `total_work_log`<br>`ContractingWith` · `fixedPoint_isFixedPt`<br>`Nat` · `le_ceil`, `ceil_lt_add_one` | P, C, Q | Checked locally |
| `prop:optimal-sigma-accelerated-gradient-inside-ppm` | `Paper.proximal_accelerated_gradient` | `Applications.PaperSpecializations` · `prox_point`, `work`<br>`Applications.Proximal` · `accelerated_constants`, `accelerated_ppm`, `models_of_convex_lipschitz_gradient`, `leadingCost_optimum`<br>`GeneralInexactness.Inner` · `total_work_log`<br>`ContractingWith` · `fixedPoint_isFixedPt`<br>`Nat` · `le_ceil`, `ceil_lt_add_one` | P, C, Q | Checked locally |
| `alg:inexact-drs` | `Paper.douglas_rachford_specialization` | `OuterConvergence` · `full_range_of_maximal`, `maximal_of_full_range`<br>`Applications.PaperSpecializations` · `scaled_maximal`, `split_terminal`<br>`Applications.Splitting` · `douglas_rachford`, `dr_maximal`, `zeros` | P, C, Q | Checked locally |
| `prop:admm` | `Paper.admm_specialization` | `Applications.ADMM` · `lift_iff_block`, `objective_block_maximal`, `projection_onto`, `resolvent_range`, `zeros`, `lift_iff`<br>`Applications.PaperSpecializations` · `admm_tests`<br>`Applications.ADMM.Objective` · `first_optimal`, `prox_range`, `regularized`, `unregularized` | P, C, Q | Checked locally |
| `prop:davis-yin` | `Paper.davis_yin_specialization` | `Applications.PaperSpecializations` · `scaled_forward`, `scaled_maximal`, `split_terminal`, `unit_map`<br>`Applications.Splitting` · `davis_yin_maximal`, `graph_iff`, `lift_iff`, `reduced_residuals`, `resolvent`, `zeros`<br>`OuterConvergence` · `full_range_of_maximal` | P, C, Q | Checked locally |
| `prop:necessary-logarithm` | `Paper.necessary_logarithm` | `InnerAnalysis.Tightness` · `counts_of_stopsAt`, `initial_quantities`, `quadratic_run_budget`, `quadratic_run_counts`, `quadratic_run_descent`, `quadratic_strong`, `quadratic_first_passing`, `quadratic_endpoint`, `final_stride_overhead`<br>`Paper.InnerProof` · `one_le_Dσ` | P, C, Q | Checked locally |
| `prop:quadratic-accuracy-lower-bound` | `Paper.quadratic_accuracy_lower_bound` | `InnerAnalysis.Tightness` · `counts_of_stopsAt`, `initial_quantities`, `skew_budget_upper`, `skew_initial_distance`, `skew_maximal`, `skew_resolves`, `skew_run_counts`, `skew_work_bounds`, `skew_stop`, `skew_initialization`<br>`Paper.InnerProof` · `one_le_Dσ`<br>`Real` · `log_le_sub_one_of_pos` | P, C, Q | Checked locally |
