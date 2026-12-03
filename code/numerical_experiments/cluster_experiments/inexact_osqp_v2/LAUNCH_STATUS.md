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
- OSQP, setup included: 850 iterations and 315 s (`osqp`, with the
  adaptive-`rho` interval of 25 that the next section replaces), 100
  iterations and 171 s (`osqp_fixed`, of which 163 s is the setup).

### OSQP's adaptive `rho` under the common cadence (found after the review)

The reviewed protocol ran OSQP in chunks of 25 iterations, so that the
common test sees every 25th iterate, with OSQP's adaptive-`rho` interval set
to 25 at setup (OSQP counts the interval from 1 in every call, so its
default of 50 would never fire inside a chunk of 25). A probe on the same
instance and machine (script outside the repository; OSQP's
`info.rho_updates` is cumulative across calls) separated the costs:

| OSQP variant | Iterations | Refactorizations | Setup | Solve | Common KKT test at the stop |
| --- | --- | --- | --- | --- | --- |
| interval 25, chunks of 25 (the reviewed `osqp`) | 850 | 2 | 82.2 s | 232.6 s | passes: (1.1e-11, 7.4e-9) |
| OSQP's defaults, one call, its own infinity-norm test every 25 | 675 | 1 | 82.4 s | 136.7 s | fails: (9.1e-12, 3.3e-8) |

Each refactorization costs about one setup (83 to 84 s, against 2.0 s per
25 iterations), so the interval of 25 cost OSQP one more of them by
iteration 675. A first reading of this result was wrong in two ways,
corrected here. OSQP 1.1.3's default adaptive `rho` is iteration-based
(`adaptive_rho = 1`, every 50 iterations, whatever `check_termination`), not
time-based, so its iteration is deterministic; and the `v1` run (750
iterations) is not the same configuration, since `v1` asked OSQP for
`eps_abs = 0.1 eps`. So the interval of 25 was a departure from OSQP's
default without a reason.

At the user's request (2026-11-18) the OSQP rows changed:

- `osqp` now runs OSQP's own schedule. OSQP ignores a change of the mode or
  the interval after setup (tested: the Python-side settings change, the
  solver's do not), but it accepts a new `rho` between calls; so the run
  keeps OSQP's settings, ends its chunks at every common test and every
  50th iteration (`osqp_chunk`, any `--kkt-every`), and after a chunk
  shorter than 50 that ends at a step takes OSQP's step itself
  (`osqp_adapt`: the solver's estimate when beyond its tolerance of the
  solver's current `rho`, on the clock, with the deadline checked after it;
  OSQP charges that refactorization to its next call's time limit too, so
  the limit given is the time left plus OSQP's `update_time`). The chunked
  run is bit for bit one uninterrupted call, adaptations included (tested on
  three designs and two lengths in a probe, and at cadences 20, 25, and 75
  in `test_osqp_row_stops_where_osqps_uninterrupted_call_first_passes`).
  Tables written before the two new columns below still read as complete
  (`LATER_FIELDS`).
- `osqp_untouched` is new: nothing of OSQP is changed but the tolerance
  (`eps_abs = eps`, `eps_rel = 0`) and the shared budgets. Its own call
  stops at its own test (`osqp_own_stop`); if the common test fails there,
  OSQP is resumed from its iterate as one more call with its own test off,
  in the same chunks, until the common test passes (tested against that
  call, through a `rho` update in the resumed call).
- `osqp_rho_updates` counts the refactorizations of every OSQP row, and
  `rho` reports the solver's `rho` at the stop.

The three rows with this code on the same instance (seed 0, 10,000 x 5,000,
`eps = 1e-8`, one BLAS thread, `results/inexact_osqp_osqprows/`, not
synced), next to the near-exact inexact run (0.50 s, 80 outer iterations):

| Row | Iterations | `rho` updates | Setup | Solve | `seconds` | Note |
| --- | --- | --- | --- | --- | --- | --- |
| `osqp` | 725 | 1 | 54.7 s | 93.4 s | 148.1 s | OSQP's default iteration, stopped by the common test |
| `osqp_untouched` | 725 | 1 | 55.7 s | 93.3 s | 149.1 s | its own stop at 675 fails the common test; resumed for 50 |
| `osqp_fixed` | 100 | 0 | 111.1 s | 5.3 s | 116.5 s | heuristic pair, scalar `rho`, unscaled |

Both default rows end on the same iterate (no `rho` update fell between 675
and 725). The review's fixes below came after this run and do not change
it: at the cadence of 25 the chunks are the same (25 divides 50), and the
run ended far from its time limit.

The user asked for the Codex review to be rerun on these changes. Round 21
found that OSQP charges a between-call refactorization to its next call's
time limit, so the limit given after a `rho` step was short by that time
(fixed: the limit is the time left plus OSQP's `update_time`; a test with a
step costing more than half of the time left fails without the fix), and
that the two new columns made earlier tables read as truncated (fixed:
`LATER_FIELDS`, tested both ways). Round 22 found that a `--kkt-every` that
neither divides nor is a multiple of 50 aborted the study after the setup
(fixed: `osqp_chunk` ends chunks at every test and every step; any cadence,
tested at 20, 25, and 75 against one uninterrupted call, and a whole study
at 20). Round 23 approved with no material findings (2026-11-18). The setups took about two thirds of this morning's (54.7 s
against 82.2 s for the same factorization): timings on this workstation
vary between sessions by that much, which is why time ratios are taken only
within one timing environment.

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

## 2026-11-18: uploaded; pilot submitted

The user reopened the ssh session and asked for the upload and the pilot.
`doctor` passed (no job of this project queued; `/scratch/gpfs` 90% full,
560 GB free). The dry-run listed 15 files, all under `inexact_osqp/`,
`inexact_osqp_v1/`, `inexact_osqp_v2/`, and `slurm/inexact_osqp*` (the
tests are not synced; the cluster does not run them), and `sync up`
transferred them (code at commit `070bee0`). `sbatch --test-only` passed
(estimated start 2026-11-20 00:31 on `della-i13n25`, partition `cpu`).

| Job | What | Array | Memory, time | QoS (assigned) |
| --- | --- | --- | --- | --- |
| 17861868 | pilot: seed 0 of each study | `0,10,20,30,40,50%6` | 4 GB, 12:00 | `short` |

The pilot asks 12 hours, the margin of the `v1` pilot, since the reviewed
code adds the replays and the OSQP rows of the small study. Its tasks write
to `results/inexact_osqp_v2/` like the rest of the campaign, so they are
not rerun. The other 54 tasks wait for the pilot's `stats` and the user's
agreement (`README.md` has the command, with
`--array 1-9,11-19,21-29,31-39,41-49,51-59%8`: it leaves out the pilot's
tasks, which a resubmission on another node would refuse to resume).

## 2026-11-18: pilot complete

All six tasks ran from 13:48 (much earlier than the test-only estimate) and
completed with exit 0; the last one at 17:13 (`watch`: `COMPLETED=6`).
`slurm_agent.py stats`, one core each at 99% CPU efficiency:

| Task | Study | Node | Elapsed | Reported memory | Suggested `--time` | `v1` suggestion |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `full_gmres_schur` | `della-r3c4n4` | 2:29:53 | 1.4 GB | 3:45 | 3:40 |
| 10 | `full_gmres_kkt` | `della-r3c4n4` | 3:29:01 | 1.8 GB | 5:15 | 4:40 |
| 20 | `full_cg_schur` | `della-r3c3n1` | 2:20:07 | 179 MB | 3:35 | 3:25 |
| 30 | `full_nystrom_schur` | `della-r3c3n1` | 0:25:50 | 1.3 GB | 0:40 | 0:25 |
| 40 | `full_gmres_schur_theta1` | `della-r3c2n16` | 2:34:41 | 1.2 GB | 3:55 | 2:15 |
| 50 | `small_gmres_schur` | `della-r3c2n16` | 0:46:52 | 670 MB | 1:15 | 0:50 |

The `stats` of tasks 10 and 40 were read on 2026-11-19, after the user
reopened the ssh session (it had closed before they could be read).

## 2026-11-19: pilot results checked; the other 54 tasks submitted

`sync down --config slurm/inexact_osqp_v2_results.env` brought the pilot's
tables to `results/inexact_osqp_v2/`; `inexact_osqp.summarize` reads them
without a warning. Every near-exact, heuristic, sweep, and joint run of the
six studies converged with the common certificate. What did not converge:

- the three OSQP rows of `full_gmres_schur`: `setup_failed` after about
  19 s, OSQP's factorization of the full-size problem (expected; error
  code 4);
- grid pairs at the shared budget: on the full-size studies 8 to 12 of the
  25 pairs (the slow corner, `rho = 0.01` with large `tau` and `(0.1, 100)`,
  and now the `rho = 100` row) stop at the 600 s time limit, where the
  workstation pilot of `v1` saw 3 stop at 50,000 outer iterations: Della's
  nodes are slower, and the budget is the same for every method; on
  `small_gmres_schur` the same 3 pairs as on the workstation stop at 50,000
  outer iterations.

The comparisons match the local ones: the `(rho, tau)` heuristic ranks first
among the converged grid pairs for the Schur solvers (GMRES at `theta = 1.6`,
CG, and the small study) and second at `theta = 1`, and is 1.8 times the
best pair for GMRES on the KKT system (rank 3 of 13); all heuristics jointly
take 0.24 to 0.29 times the near-exact time (0.34 to 0.64 with the
selection charged).

The user then asked for the rest. The largest suggested time is 5:15 and
the largest reported memory 1.8 GB, so the 54 tasks keep 8 hours, 4 GB, and
one core. A dry-run of `sync up` listed only `LAUNCH_STATUS.md` and
`README.md`, so Della runs the same code as the pilot (commit `070bee0`);
nothing was uploaded. `sbatch --test-only` passed (estimated start
2026-11-26 23:41; the pilot's estimate was a day and a half and it started
within minutes).

| Job | What | Array | Memory, time | QoS (assigned) |
| --- | --- | --- | --- | --- |
| 17932642 | the other 54 tasks | `1-9,11-19,21-29,31-39,41-49,51-59%8` | 4 GB, 8:00 | `short` |

Next: `watch 17932642`; when it completes, `stats` of a few tasks, `sync
down`, `inexact_osqp.summarize`, and `plots.inexact_osqp`.

## 2026-11-20: campaign complete

The monitor followed job 17932642 through `della-gpu`, then `della` (the
user's choice when the first session dropped); both sessions timed out once
and were reopened by the user. Accounting shows all 54 tasks `COMPLETED`;
`stats` of one task per study (19, 29, 39, 49, 59): 3:17:52, 1:52:20,
0:27:45, 2:33:06, and 0:53:25 of 8 hours, at most 1.8 GB, 99% CPU
efficiency each. `sync down` brought all 60 seeds to `results/inexact_osqp_v2/`
(10 per study); `inexact_osqp.summarize` and `plots.inexact_osqp` ran without
a warning.

Convergence (10 seeds per study):

- every near-exact, heuristic, sweep, and joint run converged with the
  common certificate on every seed of every study;
- OSQP on the full-size design: `setup_failed` on all 10 seeds (expected);
- OSQP on `small_gmres_schur`: `osqp_fixed` converged on 10 of 10 (100
  iterations; setup 360 to 420 s on Della); `osqp` and `osqp_untouched` on 4
  of 10. The other 6 stopped at the 600 s budget: on Della the factorization
  takes 170 to 210 s, each `rho` update refactors (by the times, at about
  the same cost), and these seeds needed two updates (the 4 that converged
  needed one, 480 to 540 s). A refactorization cannot be interrupted, so the
  censored runs ended 1 to 116 s past the budget (601 to 716 s); they are
  censored, with no ratio;
- grid pairs: 220 of 250 converged on the small design; 139 to 167 of 250 on
  the full-size ones (the slow corner and the `rho = 100` row at the time
  limit, as in the pilot).

Medians over the 10 seeds (`heuristics.csv`; time with the parameter
selection charged in the last column):

| Study | `(rho, tau)` heuristic (pilot distance) vs best grid pair: inner, time, with selection (rank 1) | All heuristics (pilot distance) vs near-exact: time, with selection |
| --- | --- | --- |
| `full_gmres_schur` | 0.92, 0.93, 1.69 (10 of 10) | 0.27, 0.64 |
| `full_cg_schur` | 1.05, 1.11, 1.96 (3 of 10; median rank 2) | 0.26, 0.64 |
| `full_gmres_kkt` | 1.61, 1.63, 2.17 (0 of 10; median rank 3) | 0.27, 0.39 |
| `full_gmres_schur_theta1` | 1.08, 1.07, 1.93 (0 of 10; median rank 2) | 0.26, 0.57 |
| `small_gmres_schur` | 0.91, 0.91, 1.45 (9 of 10) | 0.27, 0.62 |

The rank correlation between the predicted work and the measured inner work
over the converged grid pairs has median 0.63 to 0.76 per study. `sigma*` is
within 1.01 to 1.33 times the best `sigma` of the sweep in inner work; `s*`
takes 0.91 to 1.03 times the fastest stride's time, except for GMRES on the
KKT system (1.46), and 1.31 to 1.63 times with its calibration charged. Against OSQP on the small design, all heuristics
(pilot distance) take a median 0.0014 times `osqp`'s time (0.0035 with the
selection), over the 4 seeds where `osqp` converged, and 0.0017 times
`osqp_fixed`'s (0.0042), over all 10. Nystrom-PCG runs only its sweeps
(no verified constants).

The overview figure said "No instance where the near-exact solve converged"
for the Nystrom study, whose near-exact runs all converged: its panel is
empty because none of the compared rows runs there. The message now names
the cause (tested), and the ratio axes are labeled 0.2, 0.5, 1, 2, ... as
in `plots/sdp.py` (the powers of ten overlapped).
