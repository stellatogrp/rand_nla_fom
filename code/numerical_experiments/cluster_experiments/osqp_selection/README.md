# Parameter selection for inexact OSQP on the LASSO

`osqp_selection/` measures what choosing the parameters of inexact OSQP
beforehand buys, on the LASSO instances of the earlier studies (`studies_v1`,
`studies_v2`, `inexact_osqp_v2`: the `random_normal` design, 100,000 by
50,000, `lambda = 0.01 ||D'b||_inf`). Two questions, from the paragraph
"Selecting `rho` and `tau` for total GMRES work" of
`tex/General_inexactness.tex` (`sec:osqp`):

1. How much does the pair `(rho, tau)` that minimizes the work bound help
   against a pair fixed a priori?
2. With `sigma` and the stride `s` chosen as well, how do the parameters
   chosen *separately* (one rule at a time), by *alternating* the rules, and
   *jointly* (all at once from one bound) compare, with one another and with
   a priori values?

The method, its inner solvers, the separate rules, the common KKT test, the
budgets, and the clocks are those of [`inexact_osqp/`](../inexact_osqp/README.md),
imported unchanged (its `run_one` makes every run here); this package adds the
strategies, a runner, a summary, and figures. Campaign: `studies_v4/`.

## The two bounds

With `H = diag(tau I, rho I)`, `delta = min(eps / sqrt(tau), sqrt(rho) eps)`,
`d_H^2 = tau ||x*||^2 + rho ||Ax* - y*/rho||^2` (from `W_0 = 0`), the
contraction constants `(alpha, C_0)` of the inner solver at `(rho, tau)`
(`inexact_osqp.solvers.constants`), and the constants `c_{sigma,theta}` and
`D_{sigma,theta}` of the relaxed inexact method:

```text
K = d_H^2 / (c_{sigma,theta} delta^2)                 outer iterations
N = s + log D_{sigma,theta} / log(1/alpha)            inner iterations per outer
W = K N                                               (eq:osqp-parameter-work-objective)
T = K (c_in w + c_test (1 + w / s)),  w = N + 1 / log(1/alpha)
```

`W` counts inner iterations. `T` is in seconds: the leading term of the cost
of Lemma `lem:check-frequency-s-star` with `K_up = K`, where `c_in` is the
time of an inner iteration and `c_test` that of a check, both timed on the
instance. `strategies.predicted` evaluates both.

## The strategies

`strategies.py`. The paper states one rule per block of parameters:

- **`(rho, tau)` rule**: the minimizer of `W` at fixed `(sigma, s)`
  (`heuristics.search`: a grid in `(log rho, log tau)` over `10^-4` to
  `10^4`, 8 points per decade, refined by Nelder-Mead);
- **`sigma*`**: the minimizer of `W` over `sigma` at fixed `(rho, tau, s)`;
- **`s*`**: the minimizer of the cost per outer iteration at fixed
  `(rho, tau, sigma)`, the better neighboring integer.

They are combined in three ways:

- **separately**: each rule once, in the paper's order, `(rho, tau)` at the
  a priori `(sigma, s)`, then `sigma*` at that pair, then `s*`;
- **alternating**: the rules repeated until nothing changes (the `all_*` rows
  of `inexact_osqp_v2`, `inexact_osqp.run.joint`, called unchanged);
- **jointly**: one optimization of the single objective `T` over
  `(rho, tau, sigma, s)`: a grid in `(log rho, log tau, log sigma)` (4 points
  per decade of `rho` and `tau`, 48 values of `sigma`) with the integer stride
  minimized exactly at every point (`T` is convex in `s`), refined by
  Nelder-Mead. With `theta` free it is a fifth variable in `(0, 2)`.

By construction the joint choice has the least `T` of all (tested); whether it
has the least measured time is the experiment.

A rule for `(rho, tau)` needs `d_H`: from the reference solution (*oracle*,
not charged: these rows isolate the rule) or from a run of the method at the
a priori values to `--pilot-eps` (*pilot*, charged: what a user would get).
`c_in` and `c_test` are timed once per instance, at the a priori pair, so
every strategy of an instance sees the same distance and the same costs.

## What runs on an instance

`run.py` (its docstring has the table). At the a priori `theta = 1.6`:

- **a priori**: `rho = tau = 1`, `sigma = 0.1`, `s = 1` (`apriori`); the same
  with OSQP's default pair `rho = 0.1`, `tau = 1e-6` (`apriori_osqp`); and a
  5 by 5 grid of pairs from 0.01 to 100 (`grid_rho<r>_tau<t>`), the pairs one
  might have fixed without knowing the problem;
- **one rule alone**: `rho_tau_oracle`, `rho_tau_pilot`, `sigma_only`,
  `stride_only`;
- **all parameters**: `separate_*`, `alternating_*`, `joint_*`, each with the
  oracle and the pilot distance, and `joint_theta_*` with `theta` chosen too;
- **near-exact inner solves** at the a priori pair and at OSQP's (`exact`,
  `exact_osqp`).

Measurement rules beyond those of `inexact_osqp`:

- `heuristic_seconds` charges a run everything its rule used: `||D||` by
  Lanczos (for the constants), the pilot run for a pilot distance, the
  calibration of `c_in` and `c_test` for a rule that chooses a stride, and
  the rule's own computation. A priori values and the grid cost nothing.
- Every run but the grid's is timed `--repeats` (3) times, round after round,
  so that the strategies of an instance are timed minutes apart; a run that
  did not converge, or took `--repeat-below` (120) seconds or more, is timed
  once. The method is deterministic: a repeat must reproduce the counts of
  the first timing (`repeat_identical`), and `seconds` in the summaries is
  the median of the timings.
- The grid contains the a priori pair, so `apriori` and its grid twin are
  one configuration timed twice: the `noise` comparison of the summary.
- The untimed replay behind the theory checks runs with the first timing of
  the strategies; not for the grid or OSQP's pair, whose runs can last to the
  time limit.

## Running

```bash
uv run python -m osqp_selection.run --allow-local --rows 6000 --cols 3000 \
  --solver gmres_schur --seeds 0 1 --results-dir results/osqp_selection_local --name small
uv run python -m osqp_selection.summarize --results-dir results/osqp_selection_local
uv run python -m plots.osqp_selection --results-dir results/osqp_selection_local
```

Each instance writes `seed<k>/parameters.csv` (every strategy's choice, its
selection time, and its predicted `W` and `T`), `landscape.csv`, `runs.csv`
(one row per timing), and `histories.csv`. `summarize` writes

- `instances.csv`: one row per run, the timings collapsed (median seconds);
- `summary.csv`: per study and label, counts and medians;
- `ratios.csv`: every named comparison on every instance, as
  `value(label) / value(baseline)` in outer iterations, inner iterations,
  products, seconds, and seconds with the selection; a run stopped by a
  budget gives a bound, flagged, never a ratio;
- `effects.csv`: those ratios over the instances (median, range, counts);
- `agreement.csv`: rank correlations between the bounds and the measurements.

`plots.osqp_selection` draws, per study, `rho_tau` (the predicted work over
`(rho, tau)`, the measured grid, and the chosen pairs), `strategies` (every
choice against the a priori run of the same instance), and `convergence`
(residuals against inner iterations and time for one instance), and an
`overview` of the studies.

On Della a campaign is a list of tasks, one study and one seed per line
(`studies_v4/studies.txt`), run as a Slurm array by
`slurm/osqp_selection.slurm`; see `studies_v4/README.md`.
