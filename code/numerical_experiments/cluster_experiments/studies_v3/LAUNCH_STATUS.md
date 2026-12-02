# studies_v3 launch status

## 2026-11-11: submitted

Requested by the user: retry the block Kaczmarz experiments with block sizes
around `sqrt(n)` (`sqrt(n)`, half and twice it, and a few others). The user
chose both variants (randomized and cyclic), up to 8 tasks at once, and a
3,600 s limit per inexact run (`README.md` has the design).

Before submission: `prepare` sealed 10 studies (16 configurations reserved per
randomized study, 13 per cyclic: 145 run tasks); a local calibrate stage of
the two 250-row studies produced the planned configuration lists (randomized:
`sigma* = 0.0702`, `s* = 592` and `833` steps); Ruff and all 400 tests passed
(`tests/test_campaign.py` checks the seal and that every study is at 1/4 to
4 `sqrt(n)` rows with the 3,600 s limit, the `10^7` step cap, and strides that
are fractions of a pass); `sync up --dry-run` listed 21 new or edited files
and no sealed one. No other job of the project was queued.

| Job | What | Array | Memory, time | Placement | Dependency |
| --- | --- | --- | --- | --- | --- |
| 17343875 | calibrate and set up 3 instances (10 studies) | `0-9%1` | 4 GB, 0:30 | `--nodelist=della-h12n14` | |
| 17343877 | runs | `0-144%8` | 4 GB, 4:00 | `--exclude=della-h17n4` | `afterany:17343875` |
| 17343889 | collect | `0-9%8` | 4 GB, 0:30 | any `icelake` node | `afterany:17343877` |

A run task is one configuration on 3 instances, at most 3 x 3,600 s; the
near-exact tasks stop at 3 x 600 s. Estimated 150-180 core-hours, about a day
at 8 tasks at once.

## 2026-11-11: the `studies` package changed locally after this launch

At the user's request the calibration behind `s*` was made cheaper for future
studies (`studies/inner.py` `calibrate`, `studies/study.py`): solvers whose
step costs the same wherever it falls (all but GMRES) time every step instead
of one step after nine untimed ones, the default is 30 repetitions instead of
300, and the study calibrates on its first instance's own setup instead of
building one for the calibration. This campaign was sealed with, and runs on
Della with, the previous code, archived byte for byte in
`releases/studies_r1` (equal to the `studies/*.py` entries of this seal; see
`tests/test_campaign.py`). Until this campaign's jobs have finished, the
changed `studies/` must not reach Della: the sync configurations of the
launched campaigns now exclude `/studies`, and its collect and any rerun use
the code on Della. Verify it locally with
`studies.campaign.verify(manifest, release="studies_r1")`.

## 2026-11-13: complete

All 145 run tasks and the 10 collect tasks completed (the 10 calibrate tasks
before them); the SSH session dropped twice during the run and the watch was
restarted, the jobs were unaffected. Results synced to `results/studies_v3/`:
all 435 runs finished, every instance complete, no `missing.csv`, no error.
Exact ADMM converged in all 30 runs; the near-exact baseline stopped at its
600 s cap in all 30, as designed; of the 375 inexact runs 318 converged and 57
stopped at 3,600 s. Theorem checks: Theorem 3.1 in 375 of 375 runs (largest
ratio 0.130), Lemma 3.2 in 375 of 375 (smallest 6.50), and the expected-value
bound of Theorem 4.2 in all 195 randomized runs (largest 0.037); Kaczmarz has
no deterministic per-step bound. Solver time 230 h. Figures drawn locally
(`plots.studies`): 9 per randomized study, 8 per cyclic one.

Fastest configuration in which all 3 instances converged (median seconds), the
passes over the rows it took, and the median time per pass over all inexact
runs:

| Block | Randomized: converged, fastest, passes | Cyclic: converged, fastest, passes | Time per pass (rand., cyc.) | `c_in` |
| ---: | --- | --- | --- | ---: |
| 64 | 42/42, 2,000 s (sigma 1), 3,591 | 33/33, 971 s (sigma 1), 1,792 | 0.587, 0.580 s | 0.58 ms |
| 125 | 42/42, 1,695 s (sigma 0.9), 3,596 | 33/33, 719 s (sigma 1), 1,794 | 0.477, 0.466 s | 0.95 ms |
| 250 | 42/42, 1,624 s (sigma 1), 3,553 | 33/33, 824 s (sigma 1), 1,790 | 0.491, 0.523 s | 1.97 ms |
| 500 | 36/42, 2,317 s (sigma 0.9), 3,544 | 33/33, 1,188 s (sigma 1), 1,782 | 0.716, 0.742 s | 6.8-7.1 ms |
| 1000 | 0/42 | 24/33, 2,955 s (sigma 0.1, s = 0.5 pass), 1,996 | 1.556, 1.724 s | 30 ms |

The passes to converge do not depend on the block size (about 3,550-3,600
randomized, 1,780-1,800 cyclic), as the local measurement predicted; the time
per pass is smallest at 125-250 rows (1/2 to 1 times `sqrt(n)`), where both
the runs and the calibration (`c_in` times the number of blocks, all ten
timed one after another on `della-h12n14`: 0.58, 0.49, 0.50, 0.87-0.91, 1.92-
1.96 s per pass) place it. The censored randomized runs at 500 rows are the
`s = 328` stride and `sigma = 0.01`; at 1000 rows every randomized run and the
cyclic sigma sweep at `sigma <= 0.2` hit the limit. For scale, the same
problem (side 40) took about 1 s with CG in `studies_v2`.
