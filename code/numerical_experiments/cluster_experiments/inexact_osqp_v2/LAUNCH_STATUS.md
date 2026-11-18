# inexact_osqp_v2 launch status

## 2026-11-18: prepared; not yet uploaded or submitted

Why a new campaign: the `v1` pilot (job 17817341, seed 0 of each study)
ran the code before the adversarial review of the measurements that the user
asked for on 2026-11-17 (Codex, `adversarial-review`, focus "the measured
quantities are fair and accurate"). The review was repeated after each round
of fixes until it returned "approve" with no material findings, at the
twentieth round on 2026-11-18. The fixes are the 19 commits `30c72d4` to
`b630169` on branch `worktree-inexact-osqp-lasso`; `README.md` here and
`../inexact_osqp/README.md` ("Measurement rules") list what changed. The
studies, instances, and grids are those of `v1` (tested:
`test_campaign_v2_runs_the_studies_of_v1`).

Checks: `ruff check` and `ruff format --check` pass; `tests/test_inexact_osqp.py`
gives 88 passed.

### Local run of the reviewed code (one workstation, one BLAS thread)

`small_gmres_schur`, seed 0 (10,000 x 5,000, GMRES on the Schur complement,
`theta = 1.6`, `eps = 1e-8`), results in `results/inexact_osqp_reviewed/`
(not synced). 15 minutes of wall-clock against about 10 for the same study
with the `v1` code. During the grid and heuristic runs a one-thread probe
shared the machine, so their times are a check of the code, not data.

- Every run converged by the common KKT test except the 3 grid pairs of the
  slow corner (`rho = 0.01`, `tau >= 10`; `(0.1, 100)`), which stop at
  50,000 outer iterations; 22 grid pairs converge, as in `v1`.
- Every heuristic, sweep, and near-exact run passed the decrease, outer-bound,
  and work-bound checks on its replay (`replay_identical` everywhere); no run
  needed a tightening of `delta` (the paper's terminal test implied the common
  test at its first evaluation, after 3 or 4 tests per run).
- `(rho, tau)`: the heuristic chose `(1, 0.668)` with the reference distance
  and with the pilot distance: 284 inner iterations, 0.26 s, first among the
  22 converged grid pairs (best `(1, 1)`, 315); with the selection charged,
  1.13 (oracle) and 1.43 (pilot) times the best grid pair's time.
- `sigma* = 0.024`: 313 inner iterations, 0.29 s, against 284 to 333 for
  `sigma = 0.01` to 0.2 (best 0.1); with selection 1.07 times the best.
- `s* = 3`: 0.23 s against 0.22 s for the fastest strides (2 and 5) and
  0.26 s at `s = 1`; with selection (0.23 s, the calibration) 1.62 times.
- All jointly, `(1, 0.359, 0.019, 3)`: 0.22 s, 0.29 times the near-exact
  solve (0.76 s, 968 inner iterations, 80 outer); 0.59 times with the
  selection (0.26 s) charged; within 3% of the fastest inexact run.
- OSQP, setup included: 850 iterations and 315 s (`osqp`), 100 iterations
  and 171 s (`osqp_fixed`, of which 163 s is the setup).

### OSQP's adaptive `rho` under the common cadence (found after the review)

The reviewed protocol runs OSQP in chunks of 25 iterations, so that the
common test sees every 25th iterate, and fixes OSQP's adaptive-`rho`
interval at 25: OSQP's default derives the interval from the measured setup
time (so the iteration differs from run to run) and restarts its count at
each call, so a longer interval would never fire inside a chunk. A probe on
the same instance and machine (script outside the repository, not part of
the campaign) separates the costs; OSQP's `info.rho_updates` is cumulative
across calls:

| OSQP variant | Iterations | Refactorizations | Setup | Solve | Common KKT test at the stop |
| --- | --- | --- | --- | --- | --- |
| interval 25, chunks of 25 (the campaign's `osqp`) | 850 | 2 | 82.2 s | 232.6 s | passes: (1.1e-11, 7.4e-9) |
| time-based interval, one call, its own infinity-norm test every 25 | 675 | 1 | 82.4 s | 136.7 s | fails: (9.1e-12, 3.3e-8) |

Each refactorization costs about one setup (83 to 84 s, against 2.0 s per 25
iterations). OSQP with its defaults had made one fewer by its own stop, at
219 s, where it does not yet pass the common test; how much longer it needs
to pass is not measured (the `v1` run of the same configuration stopped
after 750 iterations, the time-based interval being nondeterministic). So
the campaign's `osqp` time can overstate OSQP with its defaults by up to one
factorization here, at most 315 / 219 = 1.44 times. Every inexact run is
faster than either by more than two orders of magnitude, and at the full
size OSQP's setup fails, so no conclusion changes; a table that quotes the
`osqp` time should say so.

The same probes show that OSQP's factorization time depends on the values,
not only on the sparsity pattern: at the heuristic's pair (`rho = 1`,
`sigma = 0.668`) the setup takes about twice as long (163 s against 82 s
here; 147 s against 75 s on a dense 6,000 x 3,000 Gaussian probe, where
`scaling = 0`, `rho_is_vec = False`, and `adaptive_rho = False` change
nothing). That is OSQP's real cost at that pair, charged to `osqp_fixed`;
the cause is not established (TODO).

### Sizing

From the `v1` pilot's `stats` (pre-review code, Della CPU nodes): the
helper suggested 3:40, 4:40, 3:25, 0:25, 2:15, and 0:50 for tasks 0, 10,
20, 30, 40, and 50. What the review adds: one untimed replay of each
non-grid run (the `v1` code computed the same diagnostics inside the run, so
this adds one plain run each, seconds at full size) and the KKT tests (one
`A'` product per 25 updates). The full-size studies run no OSQP, so their
cost is close to `v1`'s; locally, the small study took 1.5 times as long,
mostly OSQP (below). Every task asks for 8 hours, 4 GB, and one core, at
most 8 at a time (`README.md`).

### Della

`sync up --config slurm/inexact_osqp_v2.env --dry-run` at 10:22 stopped
before transferring anything: the ssh session to `della-gpu` was closed
("No usable ssh session"). Nothing of `v2` is on Della yet.

Next, with the session reopened (`ssh della-gpu`): the dry-run must list
only `inexact_osqp/`, `inexact_osqp_v2/`, `slurm/inexact_osqp*`, and the
updated tests; then `sync up`, `sbatch --test-only` through `submit`, and the
submission of `README.md` once the user agrees.
