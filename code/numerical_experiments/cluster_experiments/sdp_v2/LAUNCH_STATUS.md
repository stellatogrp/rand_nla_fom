# sdp_v2 launch status

## 2026-11-12: submitted

Requested by the user: try the one-sided, safeguarded projection variant
(`README.md` has the design). The user chose a pilot of task 0 followed by
tasks 1 to 11 in one array, two at a time.

Before submission: Ruff and all 432 tests passed locally (23 of them in
`tests/test_sdp.py`, among them that the methods of `sdp_v1` produce the same
iterates as the archived `releases/sdp_r1`); studies up to max-cut at
`n = 800` ran locally; `sync up --config slurm/sdp_v2.env --dry-run` listed
only `sdp/` (5 changed files), `sdp_v1/LAUNCH_STATUS.md`, `sdp_v2/`, and
`slurm/sdp_v2*.env`, and the upload transferred those 10 files. `studies_v3`
was still running; these jobs exclude its two nodes.

| Job | What | Array | Memory, time | Placement |
| --- | --- | --- | --- | --- |
| 17379819 | pilot: `planted_n40` | `0` | 4 GB, 0:30 | `--exclude=della-h12n14,della-h12n15` |
| 17379858 | the other eleven studies | `1-11%2` | 4 GB, 5:00 | `--exclude=della-h12n14,della-h12n15` |

The pilot completed in 20 s on `della-h12n18` (exit 0, 51 MB reported, empty
stderr; all 57 runs converged and passed every check of `sdp.summarize`), so
the remaining tasks were submitted unchanged.

## 2026-11-12: complete

The array waited 17 minutes and finished two hours after submission. All
twelve tasks completed with exit 0 and empty stderr, on `della-h12n18`
(Xeon Platinum 8480+, the pilot), `della-r3c4n5` and `della-r3c4n12` (Xeon
Gold 6242), and `della-i13n25` (Xeon Platinum 8480CL). Wall-clock per task:
0:20, 6:32, 58:38 (`planted_n120`), 1:14, 1:01, 1:56, 3:19, 0:56, 17:07,
7:09, 24:09 (`maxcut_n400`), 46:07 (`maxcut_n800`); at most 630 MB reported.
The sources on Della are the local ones (`source_sha256`). Results:
`results/sdp_v2/` (`sync down --config slurm/sdp_v2_results.env`), table
`summary.csv`, figures `<study>/one_sided.{png,pdf}`.

**All 492 runs converged**, and the checks of `sdp_v1` (inclusions at the
returned point, Proposition 5.2, the one-step decrease and update bound of
Section 3) pass on every one of them. The new `graph` check fails on six runs
of the control with guard factor 1, as intended (below).

**1. Is every accepted pair on the graph?**

| Method | Guard factor | Runs | Accepted pairs | `B` outside the normal cone | Certificates | Failed |
| --- | --- | --- | --- | --- | --- | --- |
| guard alone | 4 (default) | 139 | 108,932 | 0 | | |
| certified | 4 (default) | 139 | 108,918 | 0 | 108,502 | 0 |
| guard alone | 1 | 36 | 23,945 | 8, in 6 runs | | |
| certified | 1 | 36 | 23,953 | 0 | 23,904 | 6 |

With the default factor the largest eigenvalue of any accepted `B` is
`7.5e-15` of the larger of `||B||` and `||Z||`; the guard sent a pair back
for more Lanczos steps 0.12 times per accepted pair. With factor 1 (tasks 6
and 7) the guard alone accepted eight pairs whose `B` has a positive
eigenvalue, between `3.5e-3` and `1.4e-2` relative, at outer iterations 5 and
37 to 40; the certified method rejected a pair at outer iterations 5, 37, and
40 of the same instances (six failed certificates) and accepted none outside
the cone.

A separate local scan, not part of this campaign (guard alone, 30 more
instances: planted `n = 80, m = 160`, rank 8; max-cut `n = 80`, `c = 0.01`;
planted `n = 60, m = 100`, rank 3; seeds 3 to 12; `sigma = 0.1, 0.5, 0.9`; 2
and 4 guard vectors; 180 runs per factor): with factor 4 none of 95,398
accepted pairs was outside the cone, with factor 1, 147 pairs in 79 runs.

**2. Products with `M` per outer iteration** (median over the instances;
range over `sigma` and the guard sizes) and the median subspace dimension of
the certified method:

| Study | `n` | Rank of the solution | Two-sided | One-sided | Subspace |
| --- | --- | --- | --- | --- | --- |
| `planted_n40` | 40 | 4 | 40 | 14 to 25 | 16 to 24 |
| `planted_n80` | 80 | 8 | 80 | 19 to 33 | 24 to 32 |
| `planted_n120` | 120 | 12 | 120 | 25 to 41 | 20 to 40 |
| `planted_n200` | 200 | 10 | not run | 22 to 33 | 28 to 36 |
| `maxcut_n40` | 40 | 3 or 4 | 40 | 16 to 29 | 16 to 24 |
| `maxcut_n80` | 80 | 5 | 80 | 20 to 35 | 18 to 39 |
| `maxcut_n200` | 200 | 7 | not run | 24 to 32 | 22 to 30 |
| `maxcut_n400` | 400 | 9 or 10 | not run | 37 to 38 | 30 |
| `maxcut_n800` | 800 | 14 | not run | 47 | 36 |
| `planted_n80_dual8` | 80 | 72 | 79 | 78 to 81 | 80 |

The whole space is used only at the start, where `M` has many positive
eigenvalues: among the stored iterations (the first 100 of every run and an
even sample of the rest), up to outer iteration 10 on the planted studies, 71
and 53 on max-cut at `n = 40` and 80, and 5 for `n >= 200`.
`planted_n80_dual8`, whose solution has
rank 72 of 80, saves nothing: the positive side is the wrong one to keep
explicit there.

**3. Outer iterations** of the certified method against exact proximal ADMM
on the same instance: between 1.3% fewer and 0.1% more at `sigma = 0.1`, 0 to
2.6% more at `sigma = 0.5`, and 1.3 to 10.7% more at `sigma = 0.9` (median
3.2%).

**4. Wall-clock of the projection** (`sigma = 0.5`, 4 guard vectors, median
over the instances, seconds per run; every method of a study ran in one task
on one node):

| Study | Eigendecompositions (exact) | One-sided, guard alone | One-sided, certified (pairs + certificates) |
| --- | --- | --- | --- |
| `planted_n200` | 1.62 | 0.76 | 0.87 + 0.18 |
| `maxcut_n200` | 8.60 | 4.49 | 4.95 + 0.81 |
| `maxcut_n400` | 52.9 | 25.6 | 29.3 + 5.2 |
| `maxcut_n800` (one instance) | 632 | 183 | 236 + 71 |

That is 1.9 to 2.1 times less than the eigendecompositions at `n = 200` and
400 and 3.5 times less at `n = 800` for the guard alone, and 1.5 and 2.1
times less with the certificate. Up to `n = 80` the one-sided projection is
no faster than the eigendecomposition (1.0 to 2.2 times its time), and at
`n = 120` it takes 0.8 of it. The whole run on `maxcut_n800` took 775 s
(exact), 566 s (guard alone), and 704 s (certified): this implementation
forms `B` and the test quantities as dense matrices at every check, which
costs more than the products with `M` it saves. Run times on the planted
studies are not comparable across methods, because exact proximal ADMM also
solves the linear system directly.
