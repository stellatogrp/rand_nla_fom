# studies_v4 launch status

## 2026-12-03: prepared

The user asked on 2026-12-03 for experiments, on the cluster and labelled
`studies_v4`, that measure the effect of optimizing `rho` and `tau`
beforehand against fixing them a priori, and of choosing all parameters
jointly against separately and against a priori values, on the LASSO of the
earlier studies. `README.md` has the design; the code is the new package
`../osqp_selection/` on top of `../inexact_osqp/` (unchanged since commit
`070bee0`, the code `inexact_osqp_v2` ran, already on Della).

Checks: `ruff check .` and `ruff format --check .` pass;
`tests/test_osqp_selection.py` gives 34 passed. The whole suite gives 577
passed, 1 skipped, and 5 failed: the seal tests of `studies_v1` to
`studies_v3`, `regression_v1`, and `campaign_v7`, which need the gitignored
archives (`release_history/snapshots/`, `manifests/`, pilot tables) that a
fresh git worktree does not have; no sealed source was touched.

### Local run of the campaign's settings (one workstation, one BLAS thread)

Seed 0 of a 10,000 by 5,000 design with every setting of the campaign
(`--theta 1.6 --eps 1e-8 --time-limit 600`), one study per inner solver,
results in `results/studies_v4_local/` (not synced). The three studies ran
at the same time on one machine, so their times are a check of the code, not
data: the a priori run and its twin on the grid, one configuration, have the
same counts and times 16% and 18% apart.

`small_gmres_schur` and `small_cg_schur` (74 timings each):

- Every strategy, a priori, and near-exact run converged by the common KKT
  test, and 22 of the 25 grid pairs; the 3 pairs of the slow corner
  (`rho = 0.01` with `tau >= 10`, and `(0.1, 100)`) stop at 50,000 outer
  iterations, as in the local run of `inexact_osqp_v2`.
- Every repeat reproduced the counts of its first timing. On the replays of
  the first timings the decrease and outer-bound checks pass on all 14
  replayed runs of each study and the work bound on the 13 inexact ones;
  none failed.
- GMRES: the `(rho, tau)` rule chose `(1, 0.668)`, 284 inner iterations
  against 315 for the a priori pair `(1, 1)` (0.90 times), which is also the
  best of the 25 grid pairs; OSQP's default pair `(0.1, 1e-6)` needs 5,453
  (17 times) and the median grid pair 18 times.
- GMRES, all parameters: separately `(1, 0.668, 0.0242, 3)`, alternating
  `(1, 0.359, 0.0191, 3)`, jointly `(1, 0.299, 0.0169, 3)`; 388, 373, and 370
  inner iterations and 0.80, 0.75, and 0.73 times the a priori time. With
  the selection charged every strategy is slower than the a priori run at
  this size (1.5 to 1.9 times): the runs take 0.2 s, the calibration and the
  pilot run 0.1 s.
- CG: the rule chose `(1, 0.814)` (293 inner iterations against 309);
  jointly `(1, 0.286, 0.0144, 4)` takes more inner iterations than
  separately (485 against 402) and about the same time.
- With `theta` free the bound prefers under-relaxation (`theta = 0.90` and
  0.91), and the runs are slower than at 1.6 (1.4 and 1.2 times the joint
  choice).

`small_gmres_kkt` (74 timings; its grid finished after the pilot was
submitted): the same outcomes and checks (every strategy converged, the same
3 grid pairs stop at 50,000 outer iterations, no check failed). Here the
bound misleads: the rule's pair `(0.506, 1.98)` takes 1.65 times the inner
iterations of the a priori pair (973 against 591), which is again the best
grid pair, and the choices of all parameters more still (separately
`(0.506, 1.98, 0.0405, 8)`, 2,170; jointly `(0.561, 1.78, 0.0327, 9)`,
2,054; about twice the a priori time), as the earlier campaign found for the
rule with this solver. With `theta` free (0.75) the joint choice improves
(1,367) and stays above the a priori run. OSQP's default pair needs 16,109
inner iterations (27 times).

## 2026-12-03: uploaded; pilot submitted

The user reopened the ssh session and asked for the pilot. `doctor` passed
(no job of this project queued; the `/scratch/gpfs/BSTELLATO` fileset is 98%
full, 120 GB free; this campaign writes CSV tables only). The dry-run of
`sync up --config slurm/studies_v4.env` listed 11 files, all new and all of
this campaign (`osqp_selection/`, `studies_v4/`, `slurm/osqp_selection.slurm`,
`slurm/studies_v4.env`, `slurm/studies_v4_results.env`). `sync up`
transferred them and this file (code at commit `dc9a87b`). `sbatch
--test-only` passed (estimated start 2026-12-06 23:34 on `della-r3c4n15`,
partition `cpu`; the estimates of the earlier pilots were days late for jobs
that started within minutes).

| Job | What | Array | Memory, time |
| --- | --- | --- | --- |
| 18897503 | pilot: seed 0 of each study | `0,10,20` | 4 GB, 12:00 |

The pilot's tasks write to `results/studies_v4/` like the rest of the
campaign, so they are not rerun. The other 27 tasks wait for the pilot's
`stats`, a check of its tables (and of `source_sha256` in its
`settings.json` against the local `osqp_selection.run.source_hash()`), and
the user's agreement; `README.md` has the command, with
`--array 1-9,11-19,21-29%8`.

Next: `watch 18897503` (a monitor is running); when it completes, `stats`
of each task, `sync down --config slurm/studies_v4_results.env`,
`osqp_selection.summarize`, and `plots.osqp_selection`.

## 2026-12-03: pilot complete and checked

Job 18897503 started within a minute of its submission (04:18) and ended
with all three tasks `COMPLETED`, exit 0, at 08:10.

| Task | Study | Node (CPU) | Elapsed of 12:00 | Memory reported | CPU | `stats` suggests |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `full_gmres_schur` | `della-r3c1n1` (Xeon Gold 6242, 2.80 GHz) | 02:42:25 | 861 MB | 99% | `--time=04:05:00` |
| 10 | `full_gmres_kkt` | `della-i13n7` (Xeon Gold 6242R, 3.10 GHz) | 03:51:20 | 2.3 GB | 99% | `--time=05:50:00` |
| 20 | `full_cg_schur` | `della-i13n7` | 02:37:06 | 164 MB | 99% | `--time=04:00:00` |

Checks of the tables (`sync down`, then `osqp_selection.summarize` and
`plots.osqp_selection` on `results/studies_v4/`):

- `source_sha256` in the three `settings.json` equals the local
  `osqp_selection.run.source_hash()` (`903fc583...`).
- 69, 67, and 69 timings, no `error`; every timing of a seed in one timing
  environment (one node).
- Every run with chosen parameters, the a priori run, and the near-exact run
  at the a priori pair converged with the certificate; the first two kinds
  take at most 55 s per timing. All 28, 26, and 28 repeats reproduced the
  counts of their first timing.
- The three timings of a run differ: the largest over the smallest is a
  median 1.14, 1.04, and 1.17 over the runs of the three studies and at most
  1.27, 1.16, and 1.26. The differences go round by round (on the Schur
  complement the second round of GMRES is the slowest timing of all 14 runs
  and the first round of CG of 13 of 14), so the node's speed drifts during
  a task. The tables use the median of the three and keep the smallest and
  largest; on one seed a difference in seconds under about 20% is within
  this spread, while the counts are exact.
- The 14 replays of each study reproduce their runs; the decrease and
  outer-bound checks pass on all 14 and the work bound on the 13 inexact
  ones; none failed.
- The a priori run and its twin on the grid, one configuration timed twice,
  differ by 2% or less in seconds (ratios 1.02, 0.98, 1.01) and not at all
  in counts.
- The grid: 16, 15, and 16 of the 25 pairs converged within 600 s. The row
  `rho = 100`, `(0.01, 0.01)`, `(0.01, 10)`, `(0.01, 100)`, and `(0.1, 100)`
  stop at the time limit in all three studies, and `(0.01, 0.1)` on the KKT
  system too. There the pairs `(0.01, 1)`, `(0.1, 10)`, and `(1, 100)`
  converge after 590, 564, and 542 s, so they may be censored on other seeds
  or nodes; the tables then hold bounds for them.
- GMRES on the KKT system at OSQP's default pair `(0.1, 1e-6)` stops at the
  time limit in both forms (inexact: 423 outer and 11,564 inner iterations
  in 600 s; near-exact: 33 outer), so the ratios to that pair are bounds in
  this study (at least 23.9 times the a priori time). On the Schur complement
  the pair converges (649 outer iterations, 241 s and 183 s).

What seed 0 shows (one instance per study, times within one node; the
campaign's answer is the paired ratios over the 10 seeds):

| | GMRES, Schur | GMRES, KKT | CG, Schur |
| --- | --- | --- | --- |
| A priori `(1, 1, 0.1, 1)`: inner iterations, seconds | 335, 13.4 | 616, 25.1 | 330, 12.3 |
| Best of the 25 grid pairs | `(1, 1)` | `(1, 1)` | `(1, 1)` |
| `(rho, tau)` rule: pair | `(1, 0.752)` | `(0.519, 1.93)` | `(1, 0.922)` |
| ... inner iterations, seconds (ratio to a priori) | 308, 12.3 (0.92, 0.92) | 1,113, 44.4 (1.81, 1.77) | 324, 12.3 (0.98, 0.99) |
| OSQP's default pair: inner iterations, seconds (ratio) | 5,696, 241 (17.0, 18.0) | stopped at 600 s (at least 23.9) | 5,786, 183 (17.5, 14.8) |
| Median grid pair: ratio in inner iterations, seconds | 18.5, 27.8 | 20.1, 21.6 | 18.8, 28.2 |
| `sigma*` alone, `s*` alone: ratio in seconds | 1.23, 0.86 | 1.22, 1.42 | 1.18, 0.81 |
| Separately: choice | `(1, 0.752, 0.0243, 3)` | `(0.519, 1.93, 0.0406, 8)` | `(1, 0.922, 0.0222, 3)` |
| ... inner iterations, seconds (ratio in seconds) | 400, 10.7 (0.80) | 2,194, 53.0 (2.11) | 399, 9.90 (0.80) |
| Alternating: choice | `(1, 0.407, 0.0192, 3)` | `(0.578, 1.73, 0.0368, 9)` | `(1, 0.393, 0.0162, 4)` |
| ... inner iterations, seconds (ratio in seconds) | 391, 9.65 (0.72) | 2,108, 51.6 (2.05) | 444, 9.35 (0.76) |
| Jointly: choice | `(1, 0.341, 0.0169, 3)` | `(0.574, 1.74, 0.0328, 9)` | `(1, 0.325, 0.0144, 4)` |
| ... inner iterations, seconds (ratio in seconds) | 397, 10.3 (0.77) | 2,126, 53.1 (2.11) | 500, 9.98 (0.81) |
| Jointly with `theta` free: `theta`, seconds (ratio) | 0.90, 14.2 (1.06) | 0.74, 36.9 (1.47) | 0.91, 12.0 (0.97) |
| Near-exact inner solve: seconds (ratio) | 42.2 (3.15) | 206 (8.21) | 33.9 (2.75) |
| Rank correlation of `W` with inner iterations (grid) | 0.71 | 0.44 | 0.72 |
| Rank correlation of the cost bound with seconds | 0.91 | 0.65 | 0.90 |

The rows above use the reference distance; with the pilot distance the
choices agree to three digits and the counts are the same. Choosing the
parameters costs 5.2 to 5.6 s for `||D||` (Lanczos), 4.2 to 9.4 s for the
pilot run, 5.8 to 9.0 s for the calibration of `c_in` and `c_test`, and at
most 0.11 s for a rule itself, against a priori runs of 12 to 25 s. With
that time charged, every chosen configuration is slower than the a priori
run on this instance (1.3 to 2.3 times on the Schur complement, 1.4 to 3.1
times on the KKT system); the a priori pair is already the best of the 25
grid pairs in all three studies.

Figures: `rho_tau`, `strategies`, and `convergence` of each study and the
campaign's `overview` were rendered from these tables and inspected. Three
label collisions that the full-size tables showed were fixed in
`plots/osqp_selection.py` (the count of a row stopped by the budget against
its marker, the count of a grid pair under the chosen pairs, and inline
contour labels, now a legend entry), which is not part of the code on Della.

Sizing of the rest: 12 hours as the pilot (`README.md` has the reason; the
plan had 8), 4 GB, at most 8 at a time. The code on Della is unchanged since
the pilot's upload.

Next, on the user's agreement: `sync up --dry-run` (expected: documents
only), `submit` of `--array 1-9,11-19,21-29%8` (test-only, then `--yes`), a
monitor on the job, and after it `stats` of a few tasks, `sync down`, the
summary, and the figures.

## 2026-12-03: the other 27 tasks submitted

The pilot's record and `README.md` were uploaded (two documents; code at
commit `cf57981`, sources unchanged). `sbatch --test-only` of the rest passed
(estimated start 2026-12-06 05:58 on `della-h12n18`, partition `cpu`). The
user agreed to the submission ("go ahead and submit the remaining 27
tasks"). A last `sync up --dry-run` transferred nothing.

| Job | What | Array | Memory, time |
| --- | --- | --- | --- |
| 18897503 | pilot: seed 0 of each study (complete) | `0,10,20` | 4 GB, 12:00 |
| 18915472 | seeds 1 to 9 of each study | `1-9,11-19,21-29%8` | 4 GB, 12:00 |

Next: `watch 18915472` (a monitor is running); when it completes, `stats`
of a few tasks of each study, `sync down --config
slurm/studies_v4_results.env`, `osqp_selection.summarize`, and
`plots.osqp_selection`. The sources of `osqp_selection/` and `inexact_osqp/`
stay as they are until then: every study stores their hash.
