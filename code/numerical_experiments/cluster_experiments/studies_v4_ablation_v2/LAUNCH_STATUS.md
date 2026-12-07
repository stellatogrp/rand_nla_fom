# studies_v4_ablation_v2 launch status

## 2026-12-06: the tenth variant; workstation run; Della pilot submitted

The user asked on 2026-12-05: "Add one more study testing options 1,2,3, and
4 together." The variant `combined_warm` was added to
`../osqp_ablation/run.py` (`README.md` has the design): the selection and
the choice of `combined` (short calibration, loose norm, loose pilot run),
and the run started from the pair of that loose pilot run. The start of a
run now comes from the pilot run its variant paid for and the choice of a
warm-started variant from the variant with the same steps (`rule_source`);
`warm_start` computes what it computed before.

Checks before the launch: `ruff check .` and `ruff format --check .` pass;
the whole suite gives 610 passed, 1 skipped, and 5 failed, the same five
seal tests as before (`studies_v1` to `studies_v3`, `regression_v1`: they
need gitignored archives that a fresh git worktree does not have).

Source hash: every study's settings store `96463f1547cc...`, the sources of
commit `b8afe7d`. The settings of `studies_v4_ablation` store
`f2a5e47d94e4...`; that campaign is complete and is not extended.

### Della: pilot submitted (job 19085895, tasks 0, 10, 20)

`doctor` passed and the queue was empty. `sync up --config
slurm/studies_v4_ablation_v2.env` uploaded eight files from the clean
worktree at `b8afe7d` (`osqp_ablation/run.py`, this directory, the two sync
configs, and the README and record of `studies_v4_ablation`); a second dry
run transferred nothing. The test-only submit was accepted, and the user
approved the pilot on 2026-12-06 ("Submit the della pilot"). Submitted at
17:03 with `--yes`:

```bash
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py submit slurm/osqp_ablation.slurm \
  --config slurm/studies_v4_ablation_v2.env --cpus 1 --mem 4G --time 02:00:00 \
  --array 0,10,20 --job-name rnla-studies_v4_abl2 \
  --export STUDIES=studies_v4_ablation_v2/studies.txt \
  --export RESULTS=results/studies_v4_ablation_v2
```

Job 19085895: seed 0 of each inner solver, one core and 4 GB each, results
in `results/studies_v4_ablation_v2` on Della. The sizes are those of
`studies_v4_ablation` (two hours, 4 GB, one core), within which all its
tasks completed. The campaign's files on Della are frozen until the job ends. The other 27
tasks (`--array 1-9,11-19,21-29%8`) need the user's approval after the
pilot's check.

## 2026-12-06: pilot complete and checked (job 19085895)

The three tasks started at 17:05 and COMPLETED with exit 0 by 17:55; the
error logs are empty.

| Task | Study | Node (CPU) | Elapsed of 02:00 | Memory reported | CPU |
| --- | --- | --- | --- | --- | --- |
| 0 | `full_gmres_schur` | `della-r3c3n15` (Xeon Gold 6242) | 00:15:37 | 902 MB | 99% |
| 10 | `full_gmres_kkt` | `della-r3c3n15` (Xeon Gold 6242) | 00:49:43 | 1.3 GB | 99% |
| 20 | `full_cg_schur` | `della-r3c3n8` (Xeon Gold 6242) | 00:12:15 | 717 MB | 99% |

All three landed on Xeon Gold 6242 nodes, the slowest of the CPU models the
KKT study met in `studies_v4_ablation` (a priori run 27 s there on that
model against 10 s on the EPYC 9654; 26.9 s here). The limit of two hours
keeps a factor 2.4 over the longest task.

Checks (results synced to `results/studies_v4_ablation_v2/`):

- 57 run timings per task: every run converged with the certificate at
  `1e-8` and every repeat retraced its first timing; no variant failed.
- Source hash `96463f1547cc...` in the three settings. The instances are
  those of `studies_v4` (`||D||` and `lambda` to `1e-12`, the same pilot
  counts).
- The ratio of the largest to the smallest of a run's three timings is at
  most 1.063, 1.110, and 1.085.

Seed 0 only, so one instance per inner solver (GMRES on the Schur
complement, GMRES on the KKT system, CG on the Schur complement), seconds
relative to the a priori run of the instance (14.3 s, 26.9 s, 11.1 s):

| Variant | Run | Selection and run |
| --- | --- | --- |
| baseline | 0.73, 2.14, 0.79 | 2.01, 3.11, 2.06 |
| 4: `warm_start` | 0.43, 1.40, 0.37 | 1.71, 2.37, 1.64 |
| 1, 2, 3: `combined` | 0.73, 2.22, 0.80 | 0.93, 2.41, 1.01 |
| 1, 2, 3, 4: `combined_warm` | 0.62, 2.02, 0.69 | 0.82, 2.20, 0.90 |

`combined_warm` runs with the parameters of `combined` and takes 0.85, 0.91,
and 0.86 of its run (0.85, 0.90, and 0.86 of its inner iterations).

The test-only submit of the other 27 tasks was accepted; it needs the
user's approval:

```bash
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py submit slurm/osqp_ablation.slurm \
  --config slurm/studies_v4_ablation_v2.env --cpus 1 --mem 4G --time 02:00:00 \
  --array '1-9,11-19,21-29%8' --job-name rnla-studies_v4_abl2 \
  --export STUDIES=studies_v4_ablation_v2/studies.txt \
  --export RESULTS=results/studies_v4_ablation_v2
```

## 2026-12-06: workstation run complete

### What ran

All 30 tasks of `studies.txt` on the laptop of `studies_v4_ablation` (Apple
M5 Max, one BLAS thread, numpy 2.5.4, scipy 1.18.1), on AC power, from 16:47
to 18:14, the three studies at the same time; results in
`results/studies_v4_ablation_v2_laptop/` (gitignored): `ablation.csv`,
`effects.csv`, `steps.csv`, and the figures `ablation`, `path`,
`ablation_effects`, and `selection_process`, each as PNG and PDF.

- 570 run timings per study, 1,710 in all (19 runs of an instance, three
  timings each): every run converged with the certificate at `1e-8` and
  every repeat retraced its first timing. No variant failed.
- Source hash `96463f1547cc...`. The 30 instances are those of `studies_v4`
  (`||D||` and `lambda` to `1e-12`, the same pilot counts).
- One host. The ratio of the largest to the smallest of a run's three
  timings has median 1.043, 1.007, and 1.041 (GMRES on the Schur complement,
  GMRES on the KKT system, CG on the Schur complement), 90th percentile
  1.095, 1.040, and 1.087, and maximum 1.135, 1.097, and 1.168.
- One seed was computed twice. Seed 3 of the KKT study was running when the
  two Schur studies ended, and its three rounds differed by a factor 1.2
  (median over its runs of the largest over the smallest timing: 1.21,
  against at most 1.04 for every other seed of the study). It was recomputed
  alone with `--force` at 18:14 (now 1.004); the tables it replaced are in
  `results/studies_v4_ablation_v2_laptop_replaced/`.

A first attempt, from 13:33, is not this data set. The laptop was on
battery in low power mode (`pmset`: `powermode 1`), where the runs take 1.4
to 1.5 times longer (a priori run 4.51 s, 7.78 s, and 4.22 s). The lid was
closed at 14:19 and the system slept until 16:35 (`pmset -g log`); the
charger was attached at 16:45, which ended low power mode and changed the
speed in the middle of the seeds then running. The campaign was started
again on AC power. What the first attempt had finished is kept as a second
measurement in another timing environment,
`results/studies_v4_ablation_v2_laptop_battery/`: the two Schur studies (10
seeds each) and seeds 0 to 2 of the KKT study, which had finished before the
sleep (the folders `seed3` and `seed4` there are unfinished). Seed 9 of
GMRES on the Schur complement, which the sleep interrupted, was recomputed
there on battery while other runs started beside it (its rounds differ by
1.12 at the median); the tables the sleep interrupted are in
`results/studies_v4_ablation_v2_laptop_disturbed/`.

### The nine variants of `studies_v4_ablation`, measured again

The a priori run takes 3.09 s, 5.09 s, and 2.83 s (2.98 s, 4.97 s, and
2.73 s in the workstation run of `studies_v4_ablation`). Over the nine
variants and the three inner solvers, the median total relative to the a
priori run differs from that run's by at most 0.05 (stride alone with GMRES
on the Schur complement: 1.95 against 2.00; PROPACK with CG: 1.96 against
1.91) and the median total relative to the baseline by at most 0.02. Option
6 reproduces to 0.03, except where the selection fails, at 10 times
`lambda` with GMRES on the Schur complement, where the totals are four to
six a priori runs and differ by 0.25 (`path_fresh` 5.53, 2.34, and 5.88
here; `path_reuse_all` 0.69, 2.18, and 0.72).

On battery the totals of the ten variants relative to the a priori run
differ from the ones on AC power by at most 0.09 (on the seeds both have),
with seconds 1.4 to 1.5 times longer.

### Options 1, 2, 3, and 4 together

Medians over the 10 seeds with the range in brackets; the columns are GMRES
on the Schur complement, GMRES on the KKT system, and CG on the Schur
complement. Seconds are relative to the a priori run of the same instance.

| Variant | Selection | Run | Selection and run | Below the a priori run |
| --- | --- | --- | --- | --- |
| baseline | 1.46, 0.95, 1.49 | 0.74, 1.82, 0.75 | 2.22 [1.97, 2.38], 2.77 [2.72, 3.21], 2.25 [2.01, 2.35] | 0, 0, 0 of 10 |
| 4: `warm_start` | 1.46, 0.95, 1.49 | 0.44, 1.22, 0.45 | 1.90 [1.67, 2.05], 2.16 [2.13, 2.50], 1.95 [1.75, 2.06] | 0, 0, 0 |
| 5: `stride_alone` | 1.13, 0.61, 1.17 | 0.83, 1.11, 0.74 | 1.95 [1.73, 2.14], 1.72 [1.64, 1.95], 1.91 [1.78, 2.03] | 0, 0, 0 |
| 1, 2, 3: `combined` | 0.22, 0.18, 0.22 | 0.75, 1.92, 0.74 | 0.97 [0.86, 1.04], 2.10 [1.98, 2.38], 0.97 [0.88, 1.01] | 9, 0, 9 |
| 1, 2, 3, 4: `combined_warm` | 0.22, 0.18, 0.22 | 0.63 [0.54, 0.68], 1.74 [1.62, 1.90], 0.63 [0.56, 0.68] | 0.86 [0.74, 0.92], 1.92 [1.80, 2.10], 0.86 [0.77, 0.91] | 10, 0, 10 |

Relative to the baseline's total, `combined_warm` is 0.38 [0.37, 0.39],
0.69 [0.64, 0.70], and 0.38 [0.37, 0.39] (`combined`: 0.43, 0.74, 0.43).

The start from the pilot's pair, within the instance and with the same
parameters (`combined_warm` chose what `combined` chose on all 30 instances,
`warm_start` what the baseline chose):

| Warm run over cold run | Pilot run | Seconds | Inner iterations | Selection and run |
| --- | --- | --- | --- | --- |
| `combined_warm` / `combined` | to 1: 13 outer; 42, 89, 44 inner | 0.85 [0.83, 0.87], 0.90 [0.86, 0.96], 0.84 [0.77, 0.89] | 0.85, 0.90, 0.85 | 0.88 [0.87, 0.89], 0.91 [0.87, 0.96], 0.88 [0.82, 0.91] |
| `warm_start` / `baseline` | to `1e-2`: 36 outer; 113, 237, 113 inner | 0.58 [0.55, 0.61], 0.66 [0.66, 0.68], 0.62 [0.56, 0.64] | 0.57, 0.66, 0.59 | 0.86, 0.78, 0.88 |

The inner iterations a warm run saves, divided by the inner iterations of
the pilot run whose pair it starts from: 1.41 [1.32, 1.52], 2.45 [1.11,
3.66], and 1.45 [1.27, 2.05] for the loose pilot run, and 1.52, 3.05, and
1.46 for the one to `1e-2`. Inner iterations of `combined_warm` relative to
the a priori run: 1.01, 2.98, and 1.03 (`combined`: 1.19, 3.29, 1.21).

Against every other selection of the same instance, the total of
`combined_warm` is smaller on all 10 seeds with both solvers on the Schur
complement. On the KKT system it is smaller than every other selection but
`stride_alone` (1.13 [1.02, 1.16] of its total, larger on all 10 seeds),
and it stays above the a priori run on all 10.

On battery (second measurement, other timing environment): `combined_warm`
0.82 [0.76, 0.86], 1.96 [1.86, 2.04] (3 seeds), and 0.85 [0.74, 0.93], below
the a priori run on 10, 0 of 3, and 10 seeds; `combined` 0.93, 2.20, 0.96.

### What the results show

- With the four options together, selection plus run is below the a priori
  run on every seed with both solvers on the Schur complement: 0.86 of it at
  the median, and at most 0.92. With options 1, 2, and 3 alone it was 0.97
  and below on 9 of 10.
- The loose pilot run's pair shortens the run to 0.85 of the cold run (0.84
  with CG), which is 0.88 of the total. That is less than the pair of the
  pilot run to `1e-2` gives the baseline (0.58 and 0.62 of the run), and the
  two savings do not add: the loose pilot run is the cheaper one because it
  stops after 13 outer iterations instead of 36, and it hands over a pair
  that is further from the solution.
- Per inner iteration spent in the pilot run the two starts save about the
  same on the Schur complement (1.4 to 1.5 inner iterations of the run per
  inner iteration of the pilot run). That the saving exceeds what the pilot
  run spent has not been explained. One candidate (not tested): the pilot
  run works at the a priori values, where a run needs fewer inner
  iterations than at the chosen parameters (by 1.19 and 1.21 times).
- On the KKT system nothing changes in kind: the total is 1.92 a priori
  runs, the best of the variants that choose `(rho, tau)`, and still above
  `stride_alone` (1.72), because the rule's `(rho, tau)` is worse than the a
  priori pair there.
- The second measurement of the first nine variants agrees with the first
  to 0.05 a priori runs, on another day and beside another variant.

### Caveats

- One laptop; the Della run (pilot above) measures the same on other CPUs.
- The pair comes from a pilot run at the a priori parameters stopped at an
  absolute tolerance of 1. How good a start it is depends on the scale of
  the problem; no other tolerance was tried with the warm start.
- The rules still see the distance from zero: the choice is not adapted to
  the start. A rule that used the shorter distance was not tried.
- Options 5 and 4 together (stride alone needs no pilot run, so there is no
  pair to start from) and option 6 with the warm start were not measured.

## 2026-12-06: the other 27 tasks submitted (job 19089342)

The user approved them on 2026-12-06 ("Run the other seeds as well"). The
worktree was clean at commit `c5c1a2e` and `sync up --dry-run` transferred
nothing (the code on Della is that of the pilot, hash `96463f1547cc...`).
Submitted at 18:29 with the command of the pilot's section and `--yes`: job
19089342, tasks 1-9, 11-19, and 21-29 (seeds 1 to 9 of each inner solver),
at most 8 at a time, results in `results/studies_v4_ablation_v2` on Della
next to the pilot's. The campaign's files on Della are frozen until the job
ends.

## 2026-12-06: campaign complete on Della (jobs 19085895 + 19089342)

### What ran

The 27 tasks of job 19089342, submitted at 18:29, all COMPLETED by 20:19;
the error logs are empty. Three of them:

| Task | Study | Node (CPU) | Elapsed of 02:00 | Memory reported | CPU |
| --- | --- | --- | --- | --- | --- |
| 5 | `full_gmres_schur` | `della-r3c4n4` (Xeon Gold 6242) | 00:16:30 | 939 MB | 99% |
| 17 | `full_gmres_kkt` | `della-r3c4n6` (Xeon Gold 6242) | 00:50:55 | 1.3 GB | 99% |
| 29 | `full_cg_schur` | `della-r3c3n13` (Xeon Gold 6242) | 00:15:01 | 700 MB | 99% |

With the pilot, all 30 tasks ran on Xeon Gold 6242 nodes, 11 of them (4, 6,
and 5 for GMRES on the Schur complement, GMRES on the KKT system, and CG on
the Schur complement). The campaign is on one CPU model, unlike
`studies_v4_ablation` on Della, which met three. The a priori run takes
14.70 s, 27.19 s, and 12.85 s (median over the seeds).

Results of all 30 tasks are in `results/studies_v4_ablation_v2/`
(gitignored): `ablation.csv`, `effects.csv`, `steps.csv`, and the figures
`ablation`, `path`, `ablation_effects` (ten rows, with options 1, 2, 3, and
4 together), and `selection_process` (Della and the workstation run of this
campaign), each as PNG and PDF.

Checks, the same as for the workstation run:

- 1,716 run timings (570, 573, and 573): every run converged with the
  certificate at `1e-8` and every repeat retraced its first timing. No
  variant failed (690 rows of `ablation.csv`, all `ok`).
- An instance has 19 distinct runs, and 20 on seed 4 of the KKT study and
  seed 5 of the CG study: there the choice with the PROPACK norm differs
  from the baseline's in the sixth or seventh digit and is timed as its own
  run; on the other 28 instances the two share one.
- Source hash `96463f1547cc...` in the three settings. The 30 instances are
  those of `studies_v4` (`||D||` and `lambda` to `1e-12`, the same pilot
  counts).
- The ratio of the largest to the smallest of a run's three timings has
  median 1.027, 1.078, and 1.008, 90th percentile 1.064, 1.154, and 1.052,
  and maximum 1.147, 1.272, and 1.085.
- On seeds 1, 2, and 4 of the KKT study the first round was faster than the
  other two: the sums over the runs are 857, 936, and 946 s; 860, 939, and
  953 s; 863, 939, and 991 s (median over the runs of the largest over the
  smallest timing: 1.12, 1.13, and 1.23; at most 1.09 on the other seven
  seeds, of which seed 6 shows the same to a smaller degree: 894, 942, and
  959 s). The cause was not established; the nodes are shared with other
  jobs. The seeds were not computed again (that needs a submission). Their
  ratios within the instance are inside the range of the other seven seeds:
  the total of `combined_warm` is 0.894, 0.909, and 0.897 of the total of
  `combined` (0.892 to 0.916 on the others) and 0.694, 0.723, and 0.744 of
  the baseline's (0.679 to 0.756). Relative to the a priori run it is 1.95,
  2.27, and 2.04 there against 2.05 to 2.31 on the others, so seeds 1 and 4
  are the two smallest of the ten.

### The ten variants

Medians over the 10 seeds with the range in brackets; the columns are GMRES
on the Schur complement, GMRES on the KKT system, and CG on the Schur
complement. Seconds are relative to the a priori run of the same instance;
the last column is relative to the baseline's total of the same instance.

| Variant | Selection | Run | Selection and run | Below the a priori run | Total over baseline's |
| --- | --- | --- | --- | --- | --- |
| baseline | 1.28, 0.90, 1.21 | 0.74, 1.96, 0.78 | 2.02 [1.80, 2.05], 2.84 [2.74, 3.13], 1.99 [1.79, 2.06] | 0, 0, 0 of 10 | 1 |
| 1: `calibration_short` | 0.80, 0.59, 0.81 | 0.74, 2.03, 0.78 | 1.54, 2.63, 1.59 | 0, 0, 0 | 0.77, 0.89, 0.80 |
| 1: `calibration_none` | 0.74, 0.56, 0.75 | 0.73, 1.99, 0.71 | 1.48, 2.54, 1.47 | 0, 0, 0 | 0.74, 0.88, 0.74 |
| 2: `norm_loose` | 0.89, 0.71, 0.81 | 0.74, 2.07, 0.77 | 1.63, 2.77, 1.59 | 0, 0, 0 | 0.81, 0.96, 0.79 |
| 3: `pilot_loose` | 1.07, 0.68, 1.00 | 0.74, 1.98, 0.79 | 1.80, 2.66, 1.80 | 0, 0, 0 | 0.90, 0.93, 0.91 |
| 4: `warm_start` | 1.28, 0.90, 1.21 | 0.43, 1.31, 0.37 | 1.71, 2.20, 1.59 | 0, 0, 0 | 0.85, 0.77, 0.80 |
| 5: `stride_alone` | 0.95, 0.54, 0.88 | 0.78, 1.26, 0.74 | 1.69, 1.80, 1.62 | 0, 0, 0 | 0.87, 0.62, 0.81 |
| 7: `norm_propack` | 1.06, 0.79, 0.99 | 0.74, 1.96, 0.78 | 1.80, 2.74, 1.77 | 0, 0, 0 | 0.89, 0.96, 0.89 |
| 1, 2, 3: `combined` | 0.20, 0.18, 0.20 | 0.74, 2.18, 0.80 | 0.94 [0.84, 0.97], 2.36 [2.17, 2.58], 1.00 [0.87, 1.02] | 10, 0, 5 | 0.47, 0.81, 0.49 |
| 1, 2, 3, 4: `combined_warm` | 0.20, 0.18, 0.20 | 0.62 [0.56, 0.64], 1.94 [1.76, 2.12], 0.68 [0.56, 0.70] | 0.83 [0.74, 0.85], 2.11 [1.95, 2.31], 0.88 [0.76, 0.91] | 10, 0, 10 | 0.41 [0.41, 0.43], 0.73 [0.68, 0.76], 0.44 [0.42, 0.45] |

The steps of the baseline's selection: the norm takes 32%, 22%, and 35% of
it, the pilot run 26%, 40%, and 27%, and the calibration 42%, 38%, and 38%
(`selection_process`).

### Options 1, 2, 3, and 4 together

The start from the pilot's pair, within the instance and with the same
parameters (`combined_warm` chose what `combined` chose on all 30 instances,
`warm_start` what the baseline chose):

| Warm run over cold run | Pilot run | Seconds | Inner iterations | Selection and run |
| --- | --- | --- | --- | --- |
| `combined_warm` / `combined` | to 1: 13 outer; 42, 89, 44 inner | 0.85 [0.83, 0.86], 0.89 [0.88, 0.91], 0.85 [0.82, 0.87] | 0.84, 0.89, 0.86 | 0.88 [0.87, 0.89], 0.90 [0.89, 0.92], 0.88 [0.86, 0.89] |
| `warm_start` / `baseline` | to `1e-2`: 36 outer; 113, 237, 113 inner | 0.59 [0.56, 0.60], 0.67 [0.65, 0.69], 0.49 [0.47, 0.54] | 0.57, 0.66, 0.45 | 0.85, 0.77, 0.80 |

The inner iterations a warm run saves, divided by the inner iterations of
the pilot run whose pair it starts from: 1.43 [1.38, 1.60], 2.99 [2.45,
3.09], and 1.76 [1.55, 2.00] for the loose pilot run, and 1.52, 3.05, and
2.39 for the one to `1e-2`. Inner iterations of `combined_warm` relative to
the a priori run: 1.01, 3.05, and 1.30 (`combined`: 1.19, 3.45, 1.51;
baseline: 1.19, 3.12, 1.50).

Against every other selection of the same instance, the total of
`combined_warm` is smaller on all 10 seeds with both solvers on the Schur
complement. On the KKT system it is smaller than every other selection but
`stride_alone` (1.19 [1.10, 1.22] of its total, larger on all 10 seeds; 0.95
of the total of `warm_start`), and it stays above the a priori run on all
10.

### Option 6

Total relative to the a priori run of that problem (GMRES on the Schur
complement, GMRES on the KKT system, CG on the Schur complement):

| `lambda` times | `path_fresh` | `path_reuse_setup` | `path_reuse_all` |
| --- | --- | --- | --- |
| 10 | 6.25, 2.57, 4.97 | 5.36, 2.02, 4.12 | 0.68, 2.34, 0.62 |
| 3 | 1.92, 2.73, 1.81 | 1.07, 2.17, 1.01 | 0.65, 2.20, 0.60 |
| 0.3 | 2.19, 2.45, 2.25 | 1.29, 2.03, 1.40 | 0.83, 1.45, 0.95 |

`path_reuse_all` is below the a priori run on 10, 0, and 10 of the 10 seeds
at each of the three values.

### Against the workstation run and the first Della campaign

- The choice depends on the host: the calibration is the one input of the
  rules measured in seconds, and relative to an inner iteration a check
  costs more on Della (`c_test / c_in` with CG: 1.37 against 1.13 on the workstation; on
  the KKT system with the short calibration: 1.03 against 0.91). With CG
  the baseline chooses stride 4 and `tau` 0.33 on Della on all 10 seeds, and
  stride 3 and `tau` 0.41 on the workstation (its inner iterations relative
  to the a priori run: 1.50 against 1.22). On the KKT system
  `combined` chooses stride 10 on 6 of the 10 seeds on Della and stride 9 on
  the others and on the workstation (its run: 2.18 a priori runs on Della,
  the baseline's 1.96; 1.92 and 1.82 on the workstation).
- `combined_warm` relative to the a priori run: 0.83, 2.11, and 0.88 on
  Della and 0.86, 1.92, and 0.86 on the workstation; below it on 10, 0, and
  10 seeds on both. `combined`: 0.94, 2.36, and 1.00 (10, 0, 5) against
  0.97, 2.10, and 0.97 (9, 0, 9).
- The warm run over the cold run of `combined`: 0.85, 0.89, and 0.85 of the
  seconds on Della, and 0.85, 0.90, and 0.84 on the workstation.
- `studies_v4_ablation` on Della ran on three CPU models (a priori run
  7.96 s, 10.77 s, and 13.13 s). The nine variants' totals relative to the a
  priori run differ from that campaign's by at most 0.20 (stride alone with
  GMRES on the Schur complement: 1.69 against 1.89; baseline on the KKT
  system: 2.84 against 2.98; `combined` there: 2.36 against 2.22), and
  their totals relative to the baseline by at most 0.05.

### What the results show

- On Della too the four options together put selection plus run below the
  a priori run on every seed with both solvers on the Schur complement: 0.83
  and 0.88 of it at the median, and at most 0.85 and 0.91. With options 1,
  2, and 3 alone and CG the total is 1.00 and below on 5 of 10 seeds; the
  start from the pilot's pair is what brings the other 5 below.
- The start from the loose pilot's pair is worth the same on both hosts,
  0.85 of the cold run on the Schur complement and 0.89 on the KKT system,
  which is 0.88 and 0.90 of the total.
- On the KKT system the total is 2.11 a priori runs, 0.73 of the
  baseline's, and above `stride_alone` (1.80) on all 10 seeds, as on the
  workstation.
- Relative to the baseline, selection and run cost 0.41, 0.73, and 0.44
  (workstation: 0.38, 0.69, 0.38).

### Caveats

- One CPU model on Della (Xeon Gold 6242) and one laptop. The nodes are
  shared; three KKT seeds show a change of speed between the rounds (above).
- The caveats of the workstation run hold: one tolerance of the pilot run
  with the warm start, rules that see the distance from zero, options 5 and
  4 together and option 6 with the warm start not measured.

## 2026-12-06: the effects figure states what `lambda` is

The user asked on 2026-12-04 that the figure explain `lambda`, saw the
proposed wording that day, and confirmed it on 2026-12-06 ("Go ahead with
the lambda wording too"). The header of option 6 in
`plots/osqp_ablation_effects.py` now reads, under its title:

> lambda is the LASSO's regularization weight:
> minimize (1/2) ||D beta - b||^2 + lambda ||beta||_1.
> Above, lambda = 0.01 ||D^T b||_inf (1% of the value that makes the
> solution zero).
> Below, the same D and b with lambda multiplied by 10, 3, and 0.3;
> the colored marks show what is reused from the problem above.

The ratio 0.01 is `lambda_ratio` of the studies' `settings.json` (the
studies drawn together must agree on it) and the factors are those found in
`ablation.csv`. The objective is that of `inexact_osqp/qp.py`, and
`lambda = lambda_ratio * max |D^T b|` is set in
`releases/regression_v9/experiments/problems.py`, the builder that
`studies/problems.py` imports. One word differs
from the wording shown on 2026-12-04: "the colored marks show", not "the
squares mark", because the marks are not square. The block of option 6
moves down by 0.52 inches; nothing else in the figure changes.

`ablation_effects.{png,pdf}` was drawn again from the unchanged tables in
`results/studies_v4_ablation_v2/`, `results/studies_v4_ablation_v2_laptop/`,
`results/studies_v4_ablation/`, and `results/studies_v4_ablation_laptop/`.
The process figure does not mention `lambda` and is unchanged.
