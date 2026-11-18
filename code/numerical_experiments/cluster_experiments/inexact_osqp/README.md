# Inexact OSQP on the LASSO

`inexact_osqp/` implements the proposals of the subsection "OSQP with an
inexact quadratic solve" of `tex/General_inexactness.tex` (`sec:osqp`, in
the ADMM section) and tests them on the LASSO instances of the earlier
studies (`studies_v1`, `studies_v2`: the `random_normal` design,
100,000 by 50,000, `lambda = 0.01 ||D'b||_inf`). It imports the LASSO from
`studies/problems.py` (and through it the sealed engine
`releases/regression_v9`) and changes nothing else in this project.

## The quadratic program

The LASSO is lifted to OSQP's problem `minimize 1/2 x'Px + q'x` subject to
`l <= Ax <= u` exactly as the earlier OSQP baselines lift it
(`experiments.baselines.qp_data`): `x = (u, v, r)`, `beta = u - v`,
`r = D beta - b`,

```text
P = diag(0, 0, I),  q = (lambda 1, lambda 1, 0),
A = [[D, -D, -I], [I, 0, 0], [0, I, 0]],  l = (b, 0, 0),  u = (b, inf, inf),
```

`n = 2d + m = 200,000` variables and as many constraint rows at full size.
`inexact_osqp/qp.py` applies it with one product with `D` or `D'` per product
with `A` or `A'`, gives the KKT pair `(x*, y*)` of the QP in closed form from
the LASSO reference solution (FISTA and a polish, as in the earlier studies;
stationarity about `1e-14`), and the extreme eigenvalues of `P + rho A'A` in
closed form from `||D||` (checked against dense eigenvalues in the tests).

OSQP itself (version 1.1.3, its direct QDLDL solve) cannot solve these
instances: its setup stops with "Integer overflow in L nonzero count" after
about 10 s (the LDL factor of the 400,000-row KKT matrix of this random sparse
design has more than 2^31 nonzeros). It works on shrunken designs, where
factorizing takes 12 s at 6,000 by 3,000 and 59 s at 10,000 by 5,000
(workstation timings, 2026-11-17).

## The method

`inexact_osqp/drs.py` is the paper's reordered relaxed Douglas-Rachford
method. With `H = diag(tau I, rho I)` and the state `W = (w_x, w_z)`, an
approximate KKT pair `(x, nu)` of the quadratic subproblem gives

```text
h = Px + q + A'nu,        zbar = Pi(Ax + nu/rho),
zeta = (h/tau, Ax - zbar),  e = (x + h/tau - w_x, Ax - nu/rho - w_z).
```

A check stops when `||zeta||_H <= delta`, accepts when
`||e||_H <= sigma ||e - zeta||_H`, and otherwise runs `s` more inner
iterations; an accepted pair updates `w_x -= theta h/tau`,
`w_z -= theta (Ax - zbar)`, and warm-starts the next subproblem. Every pair
uses `delta = min(eps/sqrt(tau), sqrt(rho) eps)`, so that every run
certifies `||h|| <= eps` and `||Ax - zbar|| <= eps` (the paper's consistent
accuracy criterion). `sigma` must be below `min(1, (2 - theta)/theta)`: 0.25
at OSQP's default relaxation `theta = 1.6`. A test checks that with exact
solves the iteration reproduces OSQP's own updates through
`S_k = (2F - I) W_k`.

## Inner solvers

| `--solver` | System | `(alpha, C_0)` |
| --- | --- | --- |
| `gmres_kkt` | GMRES on the rescaled KKT system (`eq:osqp-gmres-system`), residual norm `= ||e||_H` | `(1 - Lambda^-2, 1)`, `Lambda = 1 + ||P||/tau + sqrt(rho/tau) ||A||` |
| `gmres_schur` | GMRES on `(P + tau I + rho A'A) x = c_k`, `nu = rho (Ax - w_z)` | `(((sqrt k - 1)/(sqrt k + 1))^2, 4 (1 + rho ||A||^2/tau))` |
| `cg_schur` | conjugate gradients on the same system | as `gmres_schur` with `C_0` times `k` |
| `nystrom_schur` | Nystrom-preconditioned CG (Frangella, Tropp, Udell), rank 128 | none claimed |

`k` is the condition number of the Schur complement. GMRES is the earlier
studies' implementation (restart 200 by default, `--restart`), copied. The
KKT-system bound holds step by step, so restarts keep it; the Schur bound is
for unrestarted GMRES, so a `gmres_schur` run that restarts is labeled
`contraction = restarted` and its inner-work bounds are not checked (the
outer checks still are). The tests check each contraction bound step by step
from a warm start, and the labeling across several restarts.

## Heuristics

`inexact_osqp/heuristics.py`, with the constants of the relaxed inexact
proximal point method (`c_{sigma,theta}`, `G_{sigma,theta}`, `D_{sigma,theta}`):

- **`(rho, tau)`**: the minimizer of the leading work term
  `W(rho, tau) = d_H^2 / (c delta^2) (s + log D / log(1/alpha))`
  (`eq:osqp-parameter-work-objective`) over a grid in `(log rho, log tau)`
  (`10^-4` to `10^4`, 8 points per decade), refined by Nelder-Mead.
  `d_H^2 = tau ||x*||^2 + rho ||Ax* - y*/rho||^2` from `W_0 = 0` needs four
  numbers, from the reference solution (*oracle*) or from a run of the method
  itself at `rho = tau = 1` to `--pilot-eps` (*pilot*, its time charged).
- **`sigma*`**: the minimizer of `W` over `sigma` at fixed `(rho, tau, s)`,
  that is of `(s log(1/alpha) + log D_{sigma,theta}) / c_{sigma,theta}`.
- **`s*`**: Lemma 4.2 with `D_{sigma,theta}`, in its `K_up -> infinity` form
  as in the earlier studies, with the costs `c_in` and `c_test` timed on the
  instance; the better neighboring integer is run.
- **All three jointly**: alternate the `(rho, tau)` search at the current
  `(sigma, s)` with `sigma*` and `s*` at the current `(rho, tau)`.

## Measurement rules

- **One accuracy target for every method.** A run counts as converged only
  if a KKT test independent of the method and of `(rho, tau)` passes: with
  the multiplier `y` the method certifies (inexact OSQP: `nu + rho (Ax -
  zbar)`, which is in the normal cone at `zbar`; OSQP: its `y`),
  `||Px + q + A'y|| <= eps` and `||Ax - Pi(Ax + y)|| <= eps` in Euclidean
  norms (`LassoQP.kkt_residuals`, the natural-map residual: zero exactly at
  a KKT point, no sign thresholds, the same unit step for every method).
  Every method is tested at one cadence, `--kkt-every` (25 by default,
  OSQP's own termination-check interval), independent of `(rho, tau)` and
  `delta`, and stops at its first pass, so none over-solves past the target
  by more than the cadence: an inexact run at every 25th accepted pair and
  at every pass of the paper's terminal test (one product each,
  `kkt_tests`); OSQP every 25 iterations, run in chunks that continue from
  its own iterate with its own infinity-norm termination off. OSQP 1.1
  adapts `rho` every 50 iterations of a call (counted from 1 in each call;
  the interval cannot be changed after setup), so the chunks also end at
  those steps (`osqp_chunk`; any cadence works), and after a chunk shorter
  than 50 that ends at one the run takes OSQP's own step (`osqp_adapt`:
  its `rho` estimate, when beyond its tolerance of the current `rho`, with
  the refactorization on the clock once: OSQP also charges it to its next
  call's time limit, so that limit is the time left plus OSQP's
  `update_time`, tested). The chunked trajectory is exactly one
  uninterrupted call's, adaptations included (tested bit for bit);
  `osqp_rounds` counts the calls and `osqp_rho_updates` the
  refactorizations.
- **OSQP untouched, too.** `osqp_untouched` changes nothing of OSQP but the
  tolerance (`eps_abs = eps`, `eps_rel = 0`) and the shared budgets: one
  call with its own infinity-norm test every 25 iterations, which decides
  its first stop (`osqp_own_stop`). If the common test passes there, that
  is the run; if not, OSQP is resumed from its iterate as one more call
  with its own test off, in the same chunks, until the common test passes
  (tested against that call). It differs from `osqp` only after OSQP's own
  stop (the resumed call counts its adaptations from its own start) and
  may stop later than the first common pass, as OSQP itself would. The
  terminal test alone does not imply the target (with `nu` outside the
  normal cone the KKT residual can be `rho` times larger): when it passes
  and the KKT test does not, the run goes on with a tighter `delta`
  (`tightenings`). Every test is timed. The LASSO objective error and
  natural residual are reported for every run as multiplier-free checks.
- **`osqp_fixed` is the paper's iteration.** One scalar `rho` on every row
  (`rho_is_vec = False`), no adaptation, no scaling; a test checks its
  iterates against `eq:osqp-consensus-updates`.
- **Same clock for everyone.** `seconds` is setup-inclusive algorithm time
  (the inner solver's setup, OSQP's factorization); `total_seconds` adds the
  parameter selection. Every ratio divides like by like, against the best
  run in that quantity. Every method has the same budget, 600 s of
  setup-inclusive algorithm time (OSQP's factorization counts) and 50,000
  outer (OSQP) iterations; OSQP's timed stopping check is the two Euclidean
  residuals, and every reporting column is computed after the clock stops,
  as for the inexact runs. A run over budget is censored, never dropped.
- **What a heuristic costs.** A run carries the time of every parameter a
  heuristic computed for it: `||D||` by Lanczos, the `(rho, tau)` search,
  `sigma*`, the calibration behind `s*`, and the pilot run (rows labeled
  *pilot*). The rows labeled *oracle* or *reference distance* take the
  initial distance from the reference solution, which is not charged; they
  measure the heuristic itself, the pilot rows what a user would get.
- **Diagnostics off the timed run.** The timed run computes nothing for the
  checks; the distance to the reference fixed point and `||R(W_k)||_H` come
  from an untimed replay of the same deterministic run (`replay_identical`
  records that it retraced the timed run). The grid gets no replay by
  default, so its theory columns are empty.
- **Failures stay failures.** A heuristic run that does not converge gets no
  ratio or rank in `heuristics.csv`.
- **A validated reference.** The reference solution (FISTA and a polish) is
  W* of the theory checks, the oracle distance, and the error columns, so
  its QP pair must pass the natural-map KKT test to `1e-3 eps` (recorded as
  `truth_kkt_*`); otherwise it is recomputed once with ten times the budget,
  and if it still fails the instance stops with an error instead of
  reporting anything built on it.
- **One timing environment per instance.** Every run and parameter row
  records its timing environment (host, CPU model, BLAS threads, library
  versions). An instance is never resumed in another one (rerun it with
  `--force`), and no time ratio is computed across environments (iteration
  counts still compare); figures and tables say what they left out.
- **One provenance per study.** Every instance directory stores the settings
  and source hash it was made with, and aggregation refuses instances whose
  provenance differs from the study's. `--force` reruns instances of an
  unchanged study only; changed settings or sources need a new `--name`.

## Running

```bash
uv run python -m inexact_osqp.run --allow-local --rows 6000 --cols 3000 \
  --solver gmres_schur --seeds 0 1 --results-dir results/inexact_osqp_local --name small
uv run python -m inexact_osqp.summarize --results-dir results/inexact_osqp_local
uv run python -m plots.inexact_osqp --results-dir results/inexact_osqp_local
```

`--help` lists the flags; `run.py`'s docstring has the table of
configurations per instance (near-exact, OSQP, the `(rho, tau)` grid, the
heuristic pairs, the `sigma` and stride sweeps with `sigma*` and `s*`, and
all heuristics jointly). Each instance writes `seed<k>/runs.csv`,
`histories.csv`, `parameters.csv`, and `landscape.csv`, so one Slurm task can
run each seed; `summarize` writes `summary.csv` (five checks per run:
convergence, the certificate, the relaxed one-step decrease, the outer bound,
and the per-step and total inner work bounds of Theorem 4.3) and
`heuristics.csv` (each heuristic against the best run of its sweep, and the
rank correlation between the predicted `W` and the measured inner work over
the grid). `plots.inexact_osqp` draws `rho_tau` and `sweeps` per study and an
`overview`.

On Della a campaign is a list of tasks, one study and one seed per line
(`inexact_osqp_v2/studies.txt`), run as a Slurm array by
`slurm/inexact_osqp.slurm`; see `inexact_osqp_v2/README.md` (the
campaign with the reviewed code; `inexact_osqp_v1/` piloted the code before
the review).
