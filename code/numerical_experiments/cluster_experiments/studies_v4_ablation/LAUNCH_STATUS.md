# studies_v4_ablation launch status

## 2026-12-04: run on one workstation; Della submission staged, not submitted

The user asked on 2026-12-03 for an ablation of the seven ways to make the
parameter selection of `studies_v4` cheaper, one at a time (`README.md` has
the design). The code is the new package `../osqp_ablation/` on top of
`../osqp_selection/` and `../inexact_osqp/`; `inexact_osqp/drs.py` gained
the optional argument `start` (option 4), nothing else changed.

Checks: `ruff check .` and `ruff format --check .` pass;
`tests/test_osqp_ablation.py` gives 18 passed and, with
`tests/test_osqp_selection.py`, 52 passed. The whole suite gives 595 passed,
1 skipped, and 5 failed: the seal tests of `studies_v1` to `studies_v3` and
of `regression_v1`, which need gitignored archives that a fresh git worktree
does not have; they failed the same way before this work.

Source hashes. The ablation's settings store `f2a5e47d94e4...`, equal to the
current sources. With `start` in `drs.py` the current hash of
`osqp_selection` is `4b13337c881c...`; the settings of `studies_v4` store
`903fc58315cc...` (the same holds for `inexact_osqp_v2`). Both campaigns are
complete. A rerun of a seed into their results directories is now refused
(a study is one set of sources, and `--force` does not change that): it
needs another `--name`. A run without `start` executes the same statements
as before.

### What ran

All 30 tasks of `studies.txt` (10 seeds for each of the three inner solvers)
on one laptop (Apple M5 Max, one BLAS thread, numpy 2.5.4, scipy 1.18.1),
results in `results/studies_v4_ablation_laptop/` (gitignored). Each instance
is the 100,000 by 50,000 design of `studies_v4` (20 entries per row) with
the same seed.

- 540 run timings per study, 1,620 in all: every run converged by the common
  KKT test with the certificate at `1e-8`, and every repeat retraced the
  counts of its first timing. No variant failed (PROPACK at iteration limit
  1,000 returned on all 30 instances).
- The instances are those of `studies_v4`: on all 30 seeds `||D||` and
  `lambda` agree to `1e-12` relative and the pilot run takes the same outer
  and inner iterations.
- One host. The ratio of the largest to the smallest of a run's three
  timings has median 1.024, 1.006, and 1.027 (GMRES on the Schur complement,
  GMRES on the KKT system, CG on the Schur complement), 90th percentile
  1.071, 1.091, and 1.068, and maximum 1.160, 1.202, and 1.134.
- The three studies ran at the same time for the first half hour, and the
  test suite ran during part of the KKT study. Every comparison is a ratio
  within one instance and one process, of medians of three timings taken
  round after round, so this affects the seconds more than the ratios.

The a priori run takes 2.98 s, 4.97 s, and 2.73 s here (median over the
seeds), about a fifth of its time on Della in `studies_v4` (15.1 s, 25.2 s,
12.4 s).

### Results

All numbers are medians over the 10 seeds with the range in brackets where
given; the three columns are GMRES on the Schur complement, GMRES on the KKT
system, and CG on the Schur complement. "Selection", "run", and "total" are
seconds divided by the seconds of the a priori run of the same instance; the
last column divides the variant's total by the baseline's total.

The steps (seconds, and share of the a priori run):

| Step | GMRES, Schur | GMRES, KKT | CG, Schur | Returns |
| --- | --- | --- | --- | --- |
| Norm, ARPACK to machine precision | 1.84 (0.61) | 1.45 (0.31) | 1.84 (0.64) | 1,203 products |
| Norm, ARPACK at tolerance 0.1 | 0.096 (0.031) | 0.077 (0.016) | 0.088 (0.032) | 63 products, within 0.13% before the 5% inflation |
| Norm, PROPACK, limit 1,000 | 0.92 (0.31) | 0.84 (0.17) | 0.88 (0.32) | 651 products, relative error 5e-16 |
| Pilot run to 1e-2 | 1.00 (0.33) | 1.72 (0.35) | 0.92 (0.33) | 36 outer; 113, 237, 113 inner |
| Pilot run to 1 | 0.37 (0.12) | 0.65 (0.14) | 0.35 (0.12) | 13 outer; 42, 89, 44 inner |
| Calibration, 30 samples of 10 | 1.58 (0.52) | 1.53 (0.32) | 1.39 (0.50) | `c_test / c_in` 1.09, 0.92, 1.14 |
| Calibration, 5 samples of 3 | 0.19 (0.062) | 0.17 (0.035) | 0.17 (0.062) | `c_test / c_in` 1.07, 0.91, 1.14 |

Selection, relative to the a priori run:

| Variant | GMRES, Schur | GMRES, KKT | CG, Schur |
| --- | --- | --- | --- |
| baseline | 1.48 [1.33, 1.59] | 0.98 [0.94, 1.06] | 1.49 [1.34, 1.57] |
| 1: `calibration_short` | 1.01 [0.90, 1.09] | 0.70 [0.67, 0.76] | 1.04 [0.93, 1.10] |
| 1: `calibration_none` | 0.95 [0.85, 1.02] | 0.67 [0.63, 0.72] | 0.98 [0.88, 1.04] |
| 2: `norm_loose` | 0.89 [0.80, 0.95] | 0.68 [0.67, 0.74] | 0.87 [0.79, 0.92] |
| 3: `pilot_loose` | 1.27 [1.14, 1.37] | 0.77 [0.72, 0.83] | 1.29 [1.16, 1.36] |
| 4: `warm_start` | 1.48 [1.33, 1.59] | 0.98 [0.94, 1.06] | 1.49 [1.34, 1.57] |
| 5: `stride_alone` | 1.14 [1.02, 1.24] | 0.63 [0.60, 0.69] | 1.16 [1.04, 1.23] |
| 7: `norm_propack` | 1.17 [1.05, 1.23] | 0.82 [0.82, 0.91] | 1.16 [1.04, 1.22] |
| 1, 2, 3: `combined` | 0.21 [0.19, 0.24] | 0.19 [0.17, 0.20] | 0.22 [0.20, 0.23] |

Run, relative to the a priori run:

| Variant | GMRES, Schur | GMRES, KKT | CG, Schur |
| --- | --- | --- | --- |
| baseline | 0.75 [0.65, 0.80] | 1.82 [1.80, 2.07] | 0.74 [0.68, 0.77] |
| 1: `calibration_short` | 0.73 [0.66, 0.78] | 1.82 [1.64, 2.05] | 0.74 [0.69, 0.78] |
| 1: `calibration_none` | 0.74 [0.65, 0.77] | 1.83 [1.77, 2.04] | 0.75 [0.66, 0.77] |
| 2: `norm_loose` | 0.74 [0.65, 0.76] | 1.92 [1.81, 2.11] | 0.75 [0.66, 0.84] |
| 3: `pilot_loose` | 0.75 [0.67, 0.77] | 1.81 [1.72, 2.02] | 0.74 [0.67, 0.77] |
| 4: `warm_start` | 0.44 [0.38, 0.47] | 1.23 [1.16, 1.35] | 0.45 [0.40, 0.46] |
| 5: `stride_alone` | 0.85 [0.76, 0.91] | 1.11 [0.98, 1.31] | 0.75 [0.68, 0.85] |
| 7: `norm_propack` | 0.75 [0.65, 0.80] | 1.82 [1.80, 2.07] | 0.74 [0.68, 0.77] |
| 1, 2, 3: `combined` | 0.75 [0.64, 0.79] | 1.91 [1.64, 2.11] | 0.74 [0.67, 0.78] |

Selection and run together, relative to the a priori run, and (last three
columns) relative to the baseline:

| Variant | GMRES, Schur | GMRES, KKT | CG, Schur | vs baseline: GMRES, Schur | GMRES, KKT | CG, Schur |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 2.23 [1.98, 2.39] | 2.79 [2.74, 3.13] | 2.25 [2.02, 2.33] | 1 | 1 | 1 |
| 1: `calibration_short` | 1.75 [1.57, 1.87] | 2.50 [2.35, 2.80] | 1.79 [1.62, 1.89] | 0.79 | 0.90 | 0.80 |
| 1: `calibration_none` | 1.70 [1.50, 1.77] | 2.48 [2.43, 2.75] | 1.74 [1.54, 1.81] | 0.76 | 0.89 | 0.77 |
| 2: `norm_loose` | 1.63 [1.46, 1.70] | 2.59 [2.50, 2.85] | 1.63 [1.46, 1.76] | 0.74 | 0.91 | 0.72 |
| 3: `pilot_loose` | 2.02 [1.80, 2.12] | 2.56 [2.50, 2.83] | 2.03 [1.83, 2.12] | 0.91 | 0.92 | 0.91 |
| 4: `warm_start` | 1.92 [1.72, 2.06] | 2.19 [2.13, 2.42] | 1.95 [1.76, 2.03] | 0.86 | 0.78 | 0.87 |
| 5: `stride_alone` | 2.00 [1.79, 2.14] | 1.72 [1.62, 2.00] | 1.93 [1.73, 1.99] | 0.90 | 0.60 | 0.86 |
| 7: `norm_propack` | 1.93 [1.70, 2.03] | 2.64 [2.62, 2.95] | 1.91 [1.72, 1.98] | 0.86 | 0.95 | 0.85 |
| 1, 2, 3: `combined` | 0.96 [0.84, 1.02] | 2.09 [1.82, 2.31] | 0.96 [0.87, 1.01] | 0.43 | 0.73 | 0.43 |

The total is below the a priori run on 9, 0, and 9 of the 10 seeds for
`combined` and on no seed for every other variant.

Chosen parameters `(rho, tau, sigma, s)`, median over the seeds: the
baseline chooses `(1, 0.353, 0.017, 3)`, `(0.576, 1.74, 0.0329, 9)`, and
`(1, 0.41, 0.0157, 3)`; the cheaper steps move the median `tau` by less than
a tenth (0.327 to 0.366, 1.72 to 1.75, and 0.377 to 0.426) and the stride by
at most one;
`stride_alone` keeps `(1, 1, 0.1)` and takes `s = 2`, 12, and 3. Inner
iterations relative to the a priori run: baseline 1.19, 3.12, and 1.22;
`warm_start` 0.68, 2.09, and 0.71.

Option 6, the same design with `lambda` times a factor. Total relative to
the a priori run of that problem:

| Factor | Variant | GMRES, Schur | GMRES, KKT | CG, Schur |
| --- | --- | --- | --- | --- |
| 0.3 | `path_fresh` | 2.38 [2.16, 2.45] | 2.43 [2.19, 2.52] | 2.37 [2.17, 2.49] |
| 0.3 | `path_reuse_setup` | 1.31 [1.21, 1.34] | 1.91 [1.74, 2.00] | 1.30 [1.17, 1.36] |
| 0.3 | `path_reuse_all` | 0.83 [0.77, 0.96] | 1.40 [1.29, 1.46] | 0.85 [0.77, 0.95] |
| 3 | `path_fresh` | 2.12 [2.01, 2.28] | 2.58 [2.38, 2.81] | 2.09 [1.98, 2.38] |
| 3 | `path_reuse_setup` | 1.07 [0.97, 1.15] | 1.93 [1.76, 2.13] | 1.04 [0.98, 1.20] |
| 3 | `path_reuse_all` | 0.66 [0.63, 0.73] | 2.02 [1.96, 2.13] | 0.66 [0.64, 0.72] |
| 10 | `path_fresh` | 5.78 [5.09, 6.54] | 2.36 [2.10, 2.57] | 5.84 [5.31, 6.26] |
| 10 | `path_reuse_setup` | 4.69 [3.96, 5.43] | 1.72 [1.49, 1.90] | 4.74 [4.18, 5.11] |
| 10 | `path_reuse_all` | 0.69 [0.66, 0.72] | 2.20 [2.08, 2.26] | 0.70 [0.69, 0.78] |

`path_reuse_all` is below the a priori run on 10, 0, and 10 of the 10 seeds
at every factor. Its run against the run with freshly chosen parameters:
1.01, 0.99, and 1.03 at factor 0.3; 0.92, 1.30, and 0.92 at 3; 0.16, 1.69,
and 0.17 at 10.

### What the results show

- No single change brings selection plus run below the a priori run; the
  three cheaper steps together do on the Schur complement, barely (0.96).
  They cut the selection to 0.15 of the baseline's on the Schur complement
  and 0.19 on the KKT system, and leave the run unchanged (1.00 to 1.02 of
  the baseline's).
- By total, on the Schur complement: loose norm (0.72 to 0.74 of the
  baseline), no or short calibration (0.76 to 0.80), PROPACK and start from
  the pilot's pair (0.85 to 0.87), stride alone (0.86 to 0.90), loose pilot
  (0.91). On the KKT system: stride alone (0.60), start from the pilot's
  pair (0.78), then the cheaper steps (0.89 to 0.95).
- Options 1, 2, 3, and 7 only make a step cheaper; the choice, and so the
  run, is the baseline's to within the timing noise. The calibration matters
  least: without it (a check counted as one inner iteration) the stride is
  the same and the run is 0.99 to 1.00 of the baseline's.
- PROPACK (option 7) roughly halves the norm step at full precision (651
  products against 1,203; 0.48 to 0.57 of ARPACK's seconds); the loose
  ARPACK estimate cuts it by a factor of about 20.
- Option 4 is the only one that shortens the run (0.59, 0.66, and 0.61 of
  the baseline's); it leaves the selection as it is.
- Option 5 gives up the choice of `(rho, tau, sigma)`. On the Schur
  complement the run is then slower than the baseline's with GMRES (1.14)
  and the same with CG (1.01); on the KKT system it is much faster (0.58),
  because there the rule's `(rho, tau)` is worse than the a priori pair.
- On the KKT system the run with chosen parameters takes 1.8 to 1.9 times
  the a priori run in every variant but options 4 and 5, so a cheaper
  selection does not help; the finding of `studies_v4` stands.
- Option 6: reusing the choice of the instance on another `lambda` costs
  nothing and gives 0.66 to 0.85 of the a priori run on the Schur complement
  (all seeds, all three factors). Reusing only the norm and the costs still
  leaves a pilot run and is above the a priori run at the median (1.04 to
  1.31 at factors 0.3 and 3, and 4.7 at factor 10).
- At 10 times `lambda` the freshly chosen parameters (`rho` about 10, `tau`
  about 0.1) make the Schur runs 4.3 times slower than the a priori run (8 to
  10 times the inner iterations), while the choice reused from `lambda`
  gives 0.69 and 0.70: the rule fails on that problem. This is a finding
  about the rule, outside the options asked for; it has not been
  investigated.

### Caveats

- One laptop. On Della the steps have other shares of the a priori run: in
  `studies_v4` the norm was 0.39, 0.21, and 0.42 (here 0.61, 0.31, 0.64) and
  the whole selection 1.20, 0.94, and 1.22 (here 1.48, 0.98, 1.49), so the
  norm options save less there. The staged Della run below would measure it.
- The loose pilot tolerance is absolute. On a tiny instance (300 by 150, in
  the tests) a pilot run to 1 stopped too early and the rule then chose
  parameters with which the run hit the inner limit; at the campaign's size
  its choice ran within 7% of the baseline's on all 30 instances (0.93 to
  1.04). The tests use 0.1.
- The loose norm is an estimate inflated by 5%, not a certified bound. Here
  it was within 0.13% before the inflation on all 30 instances.
- Option 4 keeps the choice of the cold start: the rules see the distance
  from zero. A rule that used the shorter distance was not tried.
- Options 4 and 5 were not combined with the cheaper steps; no number for
  such a combination was measured.

### Della: uploaded and validated, not submitted

`sync up --config slurm/studies_v4_ablation.env` uploaded the ten files of
the campaign (the three of `osqp_ablation/`, `inexact_osqp/drs.py`, the Slurm
script and the two configs, and this directory). The test-only submit of the
pilot (tasks 0, 10, 20: seed 0 of each inner solver) was accepted:

```bash
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py submit slurm/osqp_ablation.slurm \
  --config slurm/studies_v4_ablation.env --cpus 1 --mem 4G --time 03:00:00 \
  --array 0,10,20 --job-name rnla-studies_v4_abl \
  --export STUDIES=studies_v4_ablation/studies.txt --export RESULTS=results/studies_v4_ablation
```

Nothing is submitted: a submission needs the user's approval. Expected time
of a task on Della, from the a priori times of `studies_v4` and the timings
here (an estimate, not a measurement): 20 minutes on the Schur complement,
60 to 75 minutes on the KKT system. The other 27 tasks
(`--array 1-9,11-19,21-29`) follow the pilot's `stats`.

## 2026-12-04: pilot submitted (job 18998722, tasks 0, 10, 20)

The user approved the pilot on 2026-12-04 ("Submit the della pilot"). The
worktree was clean at commit `cb43b82` and `sync up --dry-run` transferred
nothing, so Della holds the committed files. Submitted with the command
above and `--yes`: job 18998722, tasks `18998722_0` (GMRES on the Schur
complement), `_10` (GMRES on the KKT system), and `_20` (CG on the Schur
complement), seed 0 of each, results in `results/studies_v4_ablation` on
Della. The campaign's files on Della are frozen until the job ends. The
other 27 tasks are not submitted; they need the user's approval again.

## 2026-12-04: pilot complete and checked (job 18998722)

All three tasks COMPLETED with exit 0 (submitted 16:02, done 16:20); the
error logs are empty.

| Task | Study | Node (CPU) | Elapsed of 03:00 | Memory reported | CPU | `stats` suggests |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `full_gmres_schur` | `della-i13n24` (Xeon Gold 6242R, 3.10 GHz) | 00:18:01 | 900 MB | 99% | `--time=00:30:00` |
| 10 | `full_gmres_kkt` | `della-h17n11` (EPYC 9654) | 00:15:17 | 1.2 GB | 99% | `--time=00:25:00` |
| 20 | `full_cg_schur` | `della-h17n11` (EPYC 9654) | 00:05:35 | 709 MB | 98% | `--time=00:10:00` |

Results synced to `results/studies_v4_ablation/` (gitignored) and
summarized there (`ablation.csv`, `effects.csv`, `steps.csv`, the two
figures). Checks, the same as for the workstation run:

- 54 run timings per task: every run converged with the certificate, and
  every repeat retraced its first timing. No variant failed (PROPACK: 651
  products, relative error 1.2e-15).
- The settings store source hash `f2a5e47d94e4...`: the code of the
  workstation run. Each instance is seed 0 of `studies_v4` (`||D||` and
  `lambda` to `1e-12`, the same pilot counts: 36/113, 35/234, 35/111).
- Each task ran on one node, the three tasks on two CPU models, as in
  `studies_v4` (no node constraint; every comparison is within a task).
- Timing noise is larger than on the workstation. The ratio of the largest
  to the smallest of a run's three timings has median 1.023, 1.257, and
  1.041 and maximum 1.314, 1.387, and 1.130. On the KKT task the first round
  was uniformly slower (1.25 times the later two, which agree to 3%), while
  task 20 shared its node; the median of three is then a later round. On
  task 0 the node's speed changed inside the rounds (the a priori run took
  14.7, 13.4, and 17.6 s), so that task's ratios are the least certain.

Seed 0, selection and run together relative to the a priori run of the same
instance, on Della and (in parentheses) on the workstation's seed 0:

| Variant | GMRES, Schur | GMRES, KKT | CG, Schur |
| --- | --- | --- | --- |
| baseline | 2.19 (2.23) | 3.18 (3.13) | 2.28 (2.24) |
| 1: `calibration_short` | 1.63 (1.72) | 2.80 (2.80) | 1.90 (1.78) |
| 1: `calibration_none` | 1.56 (1.69) | 2.74 (2.74) | 1.76 (1.72) |
| 2: `norm_loose` | 1.85 (1.61) | 2.86 (2.82) | 1.72 (1.67) |
| 3: `pilot_loose` | 2.00 (2.00) | 2.82 (2.83) | 2.17 (2.04) |
| 4: `warm_start` | 1.83 (1.92) | 2.46 (2.42) | 1.97 (1.95) |
| 5: `stride_alone` | 1.97 (2.04) | 2.06 (2.00) | 2.01 (1.99) |
| 7: `norm_propack` | 2.00 (1.93) | 3.02 (2.95) | 1.93 (1.98) |
| 1, 2, 3: `combined` | 1.07 (0.95) | 2.40 (2.22) | 1.06 (0.99) |
| 6: `path_reuse_all`, 0.3 | 0.79 (0.80) | 1.40 (1.37) | 0.88 (0.87) |
| 6: `path_reuse_all`, 3 | 0.69 (0.73) | 2.18 (1.96) | 0.65 (0.66) |
| 6: `path_reuse_all`, 10 | 0.72 (0.72) | 2.29 (2.25) | 0.71 (0.70) |
| `path_fresh`, 10 | 5.41 (5.18) | 2.59 (2.32) | 5.41 (5.39) |

The a priori run takes 14.7 s, 8.2 s, and 5.0 s (workstation: 3.0 s, 5.3 s,
2.5 s); the two Schur tasks ran on different CPU models, so their seconds
are not comparable with each other.

What one seed shows:

- The conclusions of the workstation run hold on this seed: no single
  option brings the total below the a priori run, the run on the KKT system
  stays about twice the a priori run whatever the selection costs, and the
  reused choice pays on the Schur complement. One point is open: `combined`
  is 1.07 and 1.06 on the Schur complement here, above the a priori run,
  against 0.95 and 0.99 on the workstation. Whether the three cheaper steps
  together pay on Della needs the other seeds.
- The steps' shares, and with them the ranking of the options, depend on
  the CPU model. On the Xeon (task 0) the norm is 0.37 of the a priori run,
  the pilot run 0.31, and the calibration 0.63; on the EPYC (task 20) 0.66,
  0.34, and 0.52, close to the workstation. So option 2 saves less and
  option 1 more on the Xeon: `norm_loose` is 0.85 of the baseline's total on
  task 0 (workstation 0.72) and `calibration_none` 0.71 (0.76), which makes
  the calibration, not the norm, the largest single saving there.
- At 10 times `lambda` the freshly chosen parameters are again several
  times slower than the a priori run on the Schur complement (run 4.3 and
  3.9 times), and the reused choice is not (0.72 and 0.71).

Sizing for the other 27 tasks: the longest pilot task took 18 minutes of the
3 hours asked. Validated with `--test-only` on 2026-12-04 (not submitted;
needs the user's approval), with the throttle of `studies_v4`:

```bash
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py submit slurm/osqp_ablation.slurm \
  --config slurm/studies_v4_ablation.env --cpus 1 --mem 4G --time 02:00:00 \
  --array '1-9,11-19,21-29%8' --job-name rnla-studies_v4_abl \
  --export STUDIES=studies_v4_ablation/studies.txt --export RESULTS=results/studies_v4_ablation
```

## 2026-12-04: the other 27 tasks submitted (job 18999809)

The user approved them on 2026-12-04 ("Run the other seeds as well"). The
worktree was clean at commit `5615a16` and `sync up --dry-run` transferred
nothing. Submitted with the command above and `--yes`: job 18999809, tasks
1-9, 11-19, and 21-29 (seeds 1 to 9 of each inner solver), at most 8 at a
time, results in `results/studies_v4_ablation` on Della next to the pilot's.
The campaign's files on Della are frozen until the job ends.

## 2026-12-05: campaign complete on Della (jobs 18998722 + 18999809)

All 27 tasks of job 18999809 COMPLETED with exit 0 (started 2026-12-04
16:26; 23 were done by 17:20; the final state was read on 2026-12-05); the
error logs are empty. `stats` of three tasks:

| Task | Study | Node (CPU) | Elapsed of 02:00 | Memory reported | CPU |
| --- | --- | --- | --- | --- | --- |
| 1 | `full_gmres_schur` | `della-i13n9` (Xeon Gold 6242R) | 00:15:27 | 1.3 GB | 99% |
| 15 | `full_gmres_kkt` | `della-h16n5` (EPYC 9654) | 00:20:53 | 1.6 GB | 99% |
| 29 | `full_cg_schur` | `della-r3c2n6` (Xeon Gold 6242) | 00:12:16 | 717 MB | 99% |

Results of all 30 tasks are in `results/studies_v4_ablation/` (gitignored):
`ablation.csv`, `effects.csv`, `steps.csv`, and the figures
`ablation`, `path`, `ablation_effects` (what each option changes and its
effect), and `selection_process` (the selection as a process with each
step's share of its time, Della and the workstation), each as PNG and PDF.

Checks, the same as for the workstation run:

- 540 run timings per study, 1,620 in all: every run converged with the
  certificate, and every repeat retraced its first timing. No variant
  failed.
- Source hash `f2a5e47d94e4...` in every study's settings: the code of the
  workstation run. All 30 instances are those of `studies_v4` (`||D||` and
  `lambda` to `1e-12`, the same pilot counts).
- The tasks ran on 15 nodes of three CPU models (EPYC 9654, Xeon Gold 6242
  and 6242R), every seed on one node; every comparison is within a seed.
- Timing noise: the ratio of the largest to the smallest of a run's three
  timings has median 1.050, 1.073, and 1.029 (GMRES on the Schur complement,
  GMRES on the KKT system, CG on the Schur complement), 90th percentile
  1.273, 1.247, and 1.113, and maximum 1.763, 1.387, and 1.221: larger than
  on the workstation (medians 1.024, 1.006, 1.027).

### Results on Della

Medians over the 10 seeds with the range in brackets; columns and
quantities as in the workstation's tables above.

The steps as shares of the a priori run of the same instance (seconds are
not given: they mix CPU models):

| Step | GMRES, Schur | GMRES, KKT | CG, Schur |
| --- | --- | --- | --- |
| Norm, ARPACK to machine precision | 0.51 [0.36, 0.62] | 0.29 [0.19, 0.33] | 0.42 [0.39, 0.66] |
| Norm, ARPACK at tolerance 0.1 | 0.025 | 0.014 | 0.021 |
| Norm, PROPACK, limit 1,000 | 0.25 | 0.14 | 0.20 |
| Pilot run to 1e-2 | 0.32 [0.29, 0.34] | 0.36 [0.34, 0.39] | 0.33 [0.30, 0.35] |
| Pilot run to 1 | 0.12 | 0.14 | 0.12 |
| Calibration, 30 samples of 10 | 0.56 [0.48, 0.63] | 0.35 [0.33, 0.41] | 0.47 [0.41, 0.52] |
| Calibration, 5 samples of 3 | 0.061 | 0.035 | 0.061 |

The counts are the workstation's (1,203, 63, and 651 products; 36 and 13
outer iterations of the pilot run). `c_test / c_in` is 1.16, 0.94, and 1.37
(workstation 1.09, 0.92, 1.14).

Selection, run, and both together, relative to the a priori run:

| Variant | Selection | Run | Total |
| --- | --- | --- | --- |
| baseline | 1.33, 0.98, 1.23 | 0.74, 1.93, 0.77 | 2.11 [1.80, 2.31], 2.98 [2.75, 3.33], 2.03 [1.75, 2.28] |
| 1: `calibration_short` | 0.86, 0.67, 0.82 | 0.74, 2.02, 0.78 | 1.59 [1.37, 1.79], 2.72 [2.50, 3.12], 1.60 [1.40, 1.90] |
| 1: `calibration_none` | 0.80, 0.64, 0.76 | 0.74, 1.93, 0.70 | 1.55 [1.32, 1.73], 2.57 [2.41, 2.92], 1.47 [1.30, 1.76] |
| 2: `norm_loose` | 0.92, 0.73, 0.83 | 0.73, 2.02, 0.75 | 1.66 [1.46, 1.85], 2.72 [2.58, 3.04], 1.60 [1.37, 1.72] |
| 3: `pilot_loose` | 1.15, 0.77, 1.02 | 0.74, 1.96, 0.78 | 1.94 [1.62, 2.10], 2.69 [2.52, 3.13], 1.81 [1.61, 2.17] |
| 4: `warm_start` | 1.33, 0.98, 1.23 | 0.44, 1.34, 0.37 | 1.79 [1.55, 1.99], 2.29 [2.09, 2.57], 1.61 [1.42, 1.97] |
| 5: `stride_alone` | 1.04, 0.64, 0.90 | 0.82, 1.27, 0.72 | 1.89 [1.59, 2.03], 1.91 [1.67, 2.28], 1.61 [1.46, 2.01] |
| 7: `norm_propack` | 1.10, 0.85, 1.01 | 0.74, 1.93, 0.77 | 1.88 [1.61, 2.00], 2.83 [2.65, 3.16], 1.81 [1.54, 1.93] |
| 1, 2, 3: `combined` | 0.20, 0.19, 0.20 | 0.74, 2.05, 0.77 | 0.95 [0.82, 1.07], 2.22 [2.11, 2.71], 0.98 [0.85, 1.06] |

The total relative to the baseline's, on Della and (in parentheses) on the
workstation:

| Variant | GMRES, Schur | GMRES, KKT | CG, Schur |
| --- | --- | --- | --- |
| 1: `calibration_short` | 0.76 (0.79) | 0.89 (0.90) | 0.80 (0.80) |
| 1: `calibration_none` | 0.73 (0.76) | 0.88 (0.89) | 0.74 (0.77) |
| 2: `norm_loose` | 0.76 (0.74) | 0.93 (0.91) | 0.79 (0.72) |
| 3: `pilot_loose` | 0.91 (0.91) | 0.92 (0.92) | 0.90 (0.91) |
| 4: `warm_start` | 0.86 (0.86) | 0.77 (0.78) | 0.80 (0.87) |
| 5: `stride_alone` | 0.88 (0.90) | 0.63 (0.60) | 0.80 (0.86) |
| 7: `norm_propack` | 0.88 (0.86) | 0.95 (0.95) | 0.89 (0.85) |
| 1, 2, 3: `combined` | 0.46 (0.43) | 0.77 (0.73) | 0.49 (0.43) |

The total is below the a priori run on 8, 0, and 6 of the 10 seeds for
`combined` (workstation 9, 0, 9) and on no seed for every other variant.

Option 6, total relative to the a priori run of that problem:

| Factor | Variant | GMRES, Schur | GMRES, KKT | CG, Schur |
| --- | --- | --- | --- | --- |
| 0.3 | `path_fresh` | 2.25 [1.93, 2.52] | 2.56 [2.22, 2.79] | 2.23 [2.00, 2.57] |
| 0.3 | `path_reuse_setup` | 1.33 [1.18, 1.38] | 2.08 [1.76, 2.23] | 1.39 [1.23, 1.48] |
| 0.3 | `path_reuse_all` | 0.87 [0.78, 0.99] | 1.48 [1.29, 1.53] | 0.91 [0.85, 1.03] |
| 3 | `path_fresh` | 2.10 [1.86, 2.47] | 2.77 [2.61, 3.15] | 1.81 [1.75, 2.05] |
| 3 | `path_reuse_setup` | 1.06 [1.01, 1.32] | 2.15 [2.04, 2.36] | 1.00 [0.95, 1.10] |
| 3 | `path_reuse_all` | 0.67 [0.62, 0.88] | 2.19 [2.10, 2.30] | 0.61 [0.60, 0.66] |
| 10 | `path_fresh` | 6.46 [5.41, 9.13] | 2.73 [2.50, 3.08] | 4.99 [4.63, 5.44] |
| 10 | `path_reuse_setup` | 5.33 [4.58, 8.11] | 2.09 [1.79, 2.34] | 4.13 [3.77, 4.62] |
| 10 | `path_reuse_all` | 0.68 [0.63, 0.85] | 2.34 [2.07, 2.60] | 0.62 [0.59, 0.71] |

`path_reuse_all` is below the a priori run on 10, 0, and 9 of the 10 seeds
at factor 0.3 and on 10, 0, and 10 at factors 3 and 10.

### What Della adds to the workstation's reading

- Every conclusion of the workstation run holds on Della. The open point of
  the pilot is settled the same way as on the workstation: the three cheaper
  steps together bring selection plus run to 0.95 and 0.98 of the a priori
  run on the Schur complement, below it on 8 and 6 of 10 seeds. The margin
  is a few percent and smaller than the spread over the seeds (0.82 to
  1.07).
- The single options differ by less than on the workstation, and their
  order changes with the CPU model: on Della dropping the calibration saves
  the most (0.73 and 0.74 of the baseline's total), then the loose norm and
  the short calibration (0.76 to 0.80); on the workstation the loose norm
  was first. On the Schur complement the norm's share of the a priori run
  ranges from 0.36 to 0.66 over the seeds and their nodes.
- With CG the measured cost of a check is higher on Della
  (`c_test / c_in` 1.37), and the calibrated rule chooses otherwise than
  the uncalibrated one (stride 3 or 4 and `tau` 0.34, against stride 3 and
  `tau` 0.42). The run without calibration is then the faster one (0.92 of
  the baseline's run, range 0.88 to 1.00): the calibration bought nothing
  there.
- The failure at 10 times `lambda` reproduces: the freshly chosen
  parameters make the Schur runs 4.9 and 3.7 times slower than the a priori
  run, the reused choice gives 0.68 and 0.62.
- On the KKT system nothing changes: the run at chosen parameters is 1.9 to
  2.1 times the a priori run, and stride alone is the best single option
  (0.63 of the baseline's total).

## 2026-12-06: a tenth variant, in `studies_v4_ablation_v2`

The user asked on 2026-12-05 for "one more study testing options 1,2,3, and 4
together". The variant `combined_warm` was added to `osqp_ablation/run.py`
(the start of a run is now taken from the pilot run its variant paid for;
`warm_start` computes what it computed before). The runner's source hash is
now `96463f1547cc...`, so the hash stored by this campaign's settings
(`f2a5e47d94e4...`, on the workstation and on Della) no longer equals the
current sources, and a rerun into these results directories is refused. The
campaign is complete and its results stand. The new variant, with a second
measurement of the nine above in the same processes, is the campaign
[`../studies_v4_ablation_v2`](../studies_v4_ablation_v2/README.md). The
figures draw a row only for a variant a campaign ran, so these results keep
their nine rows.

## 2026-12-06: the effects figure states what `lambda` is

The header of option 6 of `ablation_effects` now gives the LASSO's
objective, the value of `lambda` in the problems above, and the factors of
the rows below (wording confirmed by the user on 2026-12-06; see
[`../studies_v4_ablation_v2/LAUNCH_STATUS.md`](../studies_v4_ablation_v2/LAUNCH_STATUS.md)).
The figure was drawn again from the unchanged tables of
`results/studies_v4_ablation/` and `results/studies_v4_ablation_laptop/`.
