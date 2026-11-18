# inexact_osqp_v1 launch status

## 2026-11-17: prepared and piloted locally; not yet submitted to Della

Requested by the user: a trial of the OSQP proposals of the paper on the
LASSO problems of the earlier experiments (`README.md` has the design). New
code only: `inexact_osqp/`, `plots/inexact_osqp.py`,
`tests/test_inexact_osqp.py` (38 tests), this directory, and
`slurm/inexact_osqp*`. Ruff passes; the whole suite gives 467 passed (the 38
new tests among them) and 1 skipped, and two `test_regression_v1.py` tests
fail in the fresh worktree because they read gitignored manifests that only
the main checkout has (`campaign_v7/manifests/`, `manifests/`); both pass
there.

The ssh session to Della was closed (`doctor`: "Connection closed"), so
nothing was uploaded or submitted.

### OSQP's direct solve on these designs

OSQP 1.1.3 (QDLDL, the only algebra of the installed wheel) on the lifted
LASSO QP, workstation, one thread, `eps_abs = 1e-7`:

| Design | QP variables (and constraint rows) | Setup (factorization) | Solve |
| --- | --- | --- | --- |
| 6,000 x 3,000 | 12,000 | 11.7 s | 23.4 s, 600 iterations |
| 10,000 x 5,000 | 20,000 | 58.8 s | 94.3 s, 600 iterations |
| 20,000 x 10,000 | 40,000 | 455.9 s | did not finish within the probe's 15 minutes |
| 100,000 x 50,000 (the earlier studies) | 200,000 | fails after 10 s: "Integer overflow in L nonzero count" | |

### Local pilot (one workstation, one BLAS thread, seed 0)

Results: `results/inexact_osqp_local/` (not synced; `summary.csv`,
`heuristics.csv`, the figures of each study, `overview.{png,pdf}`).

**`full_gmres_schur`** (100,000 x 50,000, GMRES on the Schur complement,
`theta = 1.6`, `eps = 1e-8`): 44 runs in 54 minutes of wall-clock (most of
it the grid: its slow corner, `rho = 0.01` with `tau >= 10` and
`(0.1, 100)`, stops at 50,000 outer iterations near 600 s). Every converged
run passed all checks of `inexact_osqp.summarize`. OSQP's setup failed as
above.

- The `(rho, tau)` heuristic chose `(1, 0.75)`, with the reference distance
  and with the pilot distance alike: 308 inner iterations, fewer than every
  grid pair (best `(1, 1)`, 335; `(1, 0.1)`, 360); the grid spans 335 to
  29,089 among the 22 pairs that converged.
- `sigma* = 0.024`: 327 inner iterations against 308 to 351 for
  `sigma = 0.01` to 0.2 (best 0.1).
- `s* = 2`: 1.88 s against 1.87 s for the best stride (2) and 2.23 s at
  `s = 1`.
- All three jointly, `(rho, tau, sigma, s) = (1, 0.41, 0.019, 3)`: 1.83 s
  of algorithm time, faster than every other inexact run, and 4.1 times
  faster than the near-exact solve (7.49 s, 985 inner iterations, 91 outer).
- Parameter selection: the `(rho, tau)` search and `sigma*` take
  milliseconds; the pilot run for the distance (0.98 s) and the calibration
  of `c_in` and `c_test` (1.30 s, 30 repetitions) are comparable to a solve
  at this accuracy, and the ratios of the figures include them.

**`small_gmres_schur`** (10,000 x 5,000; the same configurations, 10
minutes): the `(rho, tau)` heuristic ranks first among the 22 converged grid
pairs again (284 inner iterations against 315 for the best pair); all
heuristics 0.15 s against 0.57 s near-exact; OSQP 750 iterations, 110.6 s of
solve after 59 s of factorization (`osqp`), and 100 iterations, 5.8 s at the
heuristic's fixed pair without adaptation or scaling (`osqp_fixed`).

Earlier exploratory scans (6,000 x 3,000, `eps = 1e-8`, seed 0, not part of
the campaign): the heuristic's pair needs 280 inner iterations against a
measured minimum of 276 for GMRES on the Schur complement, 255 against 243
for CG at `theta = 1`, but 983 against 597 for GMRES on the KKT system
(heuristic `(0.50, 1.99)`, best `(1, 1)`): the bound `1 - Lambda^-2` of the
KKT system is looser than the Schur bound, and the choice follows it.

## Plan for Della (needs the ssh session and the user's agreement)

1. `sync up --config slurm/inexact_osqp_v1.env --dry-run` must list only
   `inexact_osqp/`, `inexact_osqp_v1/`, and `slurm/inexact_osqp*`
   (checked locally with the same excludes: 14 files before this directory).
2. Pilot one task of each workload: `--array 0,10,20,30,40,50%6`, 1 CPU,
   4 GB, 8 h (the full-size Schur pilot took 54 minutes here; Della's CPU
   nodes ran earlier sparse work 2 to 3 times slower, and GMRES on the KKT
   system works on twice the vector length). No placement constraint: the
   per-run times compare within a task (one node), not across tasks.
3. Size the other 54 tasks from `stats` of the pilots, submit them with a
   throttle of 8, then `sync down --config slurm/inexact_osqp_v1_results.env`,
   `inexact_osqp.summarize`, and `plots.inexact_osqp`.

## 2026-11-17: pilot submitted

The user reopened the ssh session and approved the upload and the pilot.
`doctor` passed (no job of this project queued; `/scratch/gpfs` 92% full,
421 GB free). `sync up --config slurm/inexact_osqp_v1.env` transferred the
16 files of the dry-run, all new paths (`inexact_osqp/`, `inexact_osqp_v1/`,
`slurm/inexact_osqp*`). `sbatch --test-only` passed; the pilot asks 12 h
instead of the 8 h first planned, as a margin for the KKT study.

| Job | What | Array | Memory, time | QoS (assigned) |
| --- | --- | --- | --- | --- |
| 17817341 | pilot: seed 0 of each study | `0,10,20,30,40,50%6` | 4 GB, 12:00 | `short` |

The remaining 54 tasks wait for the pilots' `stats` and the user's agreement.

## 2026-11-18: pilot complete; superseded by inexact_osqp_v2

All six tasks completed with exit 0 (22:28 to 01:38). `slurm_agent.py stats`:

| Task | Study | Node | Reported memory | Suggested `--time` |
| --- | --- | --- | --- | --- |
| 0 | `full_gmres_schur` | `della-r3c3n6` | 717 MB | 3:40 |
| 10 | `full_gmres_kkt` | `della-r3c1n7` | 889 MB | 4:40 |
| 20 | `full_cg_schur` | `della-i13n18` | 171 MB | 3:25 |
| 30 | `full_nystrom_schur` | `della-i13n4` | 1.3 GB | 0:25 |
| 40 | `full_gmres_schur_theta1` | `della-h16n1` | 886 MB | 2:15 |
| 50 | `small_gmres_schur` | `della-h12n15` | 677 MB | 0:50 |

Meanwhile the user asked (2026-11-17) for an adversarial review of the
measurements by Codex, fixed and repeated until it cleared; it cleared at
the twentieth round on 2026-11-18 (`../inexact_osqp_v2/LAUNCH_STATUS.md`
lists what changed). The pilot ran the code before the review, so its
results (`results/inexact_osqp_v1/` on Della, not synced) serve for sizing
only, and the campaign continues as `inexact_osqp_v2` with the reviewed
code. No further task of `v1` is submitted.
