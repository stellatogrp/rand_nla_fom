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
