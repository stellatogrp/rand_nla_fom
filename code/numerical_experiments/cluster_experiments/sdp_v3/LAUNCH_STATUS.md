# sdp_v3 launch status

## 2026-11-14: prepared and run locally; not yet submitted to Della

Requested by the user: add a rank sweep and test it (`README.md` has the
design). The `sdp` sources are those of `sdp_v2`, unchanged (same
`source_sha256`); the sweep adds only this directory, `slurm/sdp_v3*.env`,
and the cross-study figure of `plots.sdp --sweep`. Ruff and all 433 tests
pass.

The ssh session to Della was closed when the sweep was prepared, so nothing
was uploaded or submitted. Once the human has reopened it (`ssh della-gpu`)
and agreed to the submission, the commands of `README.md` run it; the six
studies took about one hour in total on a workstation.

### Local run (one workstation, one BLAS thread)

Results: `results/sdp_v3_local/` (not synced; `summary.csv`,
`sweep_rank.{png,pdf}`, `sweep_n.{png,pdf}`, and the figures of each study).
All 324 runs converged to the planted solution (distance at most `1.8e-4`;
exact proximal ADMM finds the planted rank in every instance) and passed all
five checks of `sdp.summarize`.

Safeguard, over the 216 one-sided runs (default guard factor 4): none of the
72,239 pairs accepted by the guard alone has a `B` outside the normal cone
(largest relative eigenvalue `4.6e-15`), and none of the 72,174 certificates
of the certified method failed. The guard sent a pair back 0.07 times per
accepted pair.

**Rank sweep, `n = 200`, `m = 300`** (`sigma = 0.5`; median over the three
instances; products with `M` and projection time are per outer iteration):

| Rank | `c` | Outer iterations (exact) | Products, two-sided | Products, one-sided (4 / 8 guard vectors) | Subspace (4 / 8) | Projection ms: exact / guard alone / certified |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 3 | 1,138 | 200 | 17.0 / 24.6 | 12 / 20 | 1.65 / 0.58 / 0.76 |
| 5 | 0.3 | 424 | 200 | 16.1 / 22.9 | 18 / 26 | 1.68 / 0.45 / 0.62 |
| 10 | 0.3 | 329 | 199 | 26.6 / 33.5 | 28 / 36 | 1.63 / 0.57 / 0.75 |
| 20 | 0.1 | 1,372 | 200 | 40.3 / 46.6 | 48 / 56 | 1.65 / 0.79 / 0.97 |

**Order sweep, rank 5, `m = 300`** (same conventions; the two-sided pair was
not run at `n = 400`):

| `n` | `c` | Outer iterations (exact) | Products, two-sided | Products, one-sided (4 / 8 guard vectors) | Subspace (4 / 8) | Projection ms: exact / guard alone / certified |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | 1 | 298 | 100 | 20.9 / 28.6 | 18 / 26 | 0.48 / 0.34 / 0.41 |
| 200 | 0.3 | 424 | 200 | 16.1 / 22.9 | 18 / 26 | 1.68 / 0.45 / 0.62 |
| 400 | 0.3 | 424 | not run | 18.3 / 25.9 | 18 / 26 | 6.54 / 1.29 / 1.96 |

- The two-sided pair needs `n` products at every rank, also at rank 2.
- The subspace of the one-sided pair is twice the starting block: the rank
  plus the guard vectors, extended by one block Lanczos step (median
  dimension `2 (r + 4)` and `2 (r + 8)` at every point of both sweeps). The
  products per outer iteration follow it, 14 to 59 over all `sigma` and guard
  sizes, and do not grow with `n` at fixed rank.
- The projection time of exact proximal ADMM grows with `n` as an
  eigendecomposition does (0.48, 1.68, 6.54 ms), that of the one-sided pair
  more slowly (0.34, 0.45, 1.29 ms with the guard alone): 1.4, 3.7, and 5.1
  times less, and 1.2, 2.7, and 3.3 times less with the certificates. At
  `n = 200` the gain is 2.8, 3.7, 2.9, and 2.1 times at ranks 2, 5, 10, and
  20 (guard alone); rank 2 takes more Lanczos steps per outer iteration than
  the others.
- The certified method takes between 1.1% fewer and 4.8% more outer
  iterations than exact proximal ADMM (median 0.0%, 0.3%, and 2.4% more at
  `sigma = 0.1`, 0.5, and 0.9).

These are workstation timings of one run each per instance; the Della run
would give the same counts and timings on its hosts.

## 2026-11-15: submitted

The user reopened the ssh session and asked to go ahead with the plan above.
`sync up --config slurm/sdp_v3.env --dry-run` listed seven files, none of them
code (`sdp/README.md`, `sdp_v2/LAUNCH_STATUS.md`, this directory, and
`slurm/sdp_v3*.env`), and the upload transferred those. No job of this
project was queued (`studies_v3` has finished); the exclusion of its two
nodes was kept as announced.

| Job | What | Array | Memory, time | Placement |
| --- | --- | --- | --- | --- |
| 17576657 | pilot: `planted_n100_r5` | `4` | 4 GB, 0:30 | `--exclude=della-h12n14,della-h12n15` |
| 17576984 | the other five studies | `0-3,5%2` | 4 GB, 5:00 | `--exclude=della-h12n14,della-h12n15` |

The pilot is the smallest study rather than task 0, as first announced: task 0
alone was expected to take over an hour, which a pilot should not. It
completed in 6:18 on `della-h12n18` (exit 0, 141 MB reported, empty stderr);
its 57 runs converged, passed every check, and agree with the local run in
the medians of the outer iteration and product counts. The remaining tasks
were then submitted unchanged.

## 2026-11-15: complete

All six tasks completed with exit 0 and empty stderr. Wall-clock per task:
6:18 (pilot, `planted_n100_r5`), 1:56:56 (rank 2), 1:06:16 (rank 5), 53:31
(rank 10), 3:42:24 (rank 20), 3:02:34 (`n = 400`); the rank-20 study used 74%
of the five-hour limit on a Xeon Gold 6242 node, so a larger study needs a
longer one. Reported memory was at most 338 MB, and 1.1 GB at `n = 400`. The
sources on Della are the local ones (`source_sha256`). Results:
`results/sdp_v3/` (`sync down --config slurm/sdp_v3_results.env`), table
`summary.csv`, figures `sweep_rank.{png,pdf}`, `sweep_n.{png,pdf}`, and
`<study>/one_sided.{png,pdf}`.

**All 324 runs converged to the planted solution** (distance at most
`1.8e-4`; exact proximal ADMM finds the planted rank in every instance) and
passed all five checks of `sdp.summarize`.

Safeguard, over the 216 one-sided runs (default guard factor 4): none of the
72,292 pairs accepted by the guard alone has a `B` outside the normal cone
(largest relative eigenvalue `7.1e-15`), and none of the 72,155 certificates
of the certified method failed. The guard sent a pair back 0.07 times per
accepted pair.

**Rank sweep, `n = 200`, `m = 300`** (`sigma = 0.5`; median over the three
instances; products with `M` and projection time are per outer iteration):

| Rank | Outer iterations (exact) | Products, two-sided | Products, one-sided (4 / 8 guard vectors) | Subspace (4 / 8) | Projection ms: exact / guard alone / certified | Host |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 1,138 | 200 | 17.0 / 24.6 | 12 / 20 | 4.58 / 1.95 / 2.53 | `della-h12n18` |
| 5 | 424 | 200 | 16.1 / 22.9 | 18 / 26 | 5.41 / 2.08 / 2.84 | `della-r3c4n5` |
| 10 | 329 | 199 | 26.5 / 33.4 | 28 / 36 | 5.32 / 2.49 / 3.27 | `della-r3c4n5` |
| 20 | 1,372 | 200 | 40.3 / 46.6 | 48 / 56 | 5.35 / 3.06 / 3.86 | `della-r3c4n16` |

**Order sweep, rank 5, `m = 300`** (same conventions; the two-sided pair was
not run at `n = 400`):

| `n` | Outer iterations (exact) | Products, two-sided | Products, one-sided (4 / 8 guard vectors) | Subspace (4 / 8) | Projection ms: exact / guard alone / certified | Host |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | 298 | 100 | 20.9 / 28.6 | 18 / 26 | 1.07 / 0.97 / 1.19 | `della-h12n18` |
| 200 | 424 | 200 | 16.1 / 22.9 | 18 / 26 | 5.41 / 2.08 / 2.84 | `della-r3c4n5` |
| 400 | 424 | not run | 18.3 / 25.8 | 18 / 26 | 25.4 / 8.35 / 12.7 | `della-r3c4n15` |

- The two-sided pair needs `n` products at every rank, also at rank 2.
- The subspace of the one-sided pair is twice the starting block, the rank
  plus the guard vectors extended by one block Lanczos step: its median
  dimension is `2 (r + 4)` and `2 (r + 8)` at every point of both sweeps. The
  products per outer iteration follow it (14 to 59 over all `sigma` and guard
  sizes) and do not grow with `n` at fixed rank.
- Every study ran on one node, but the studies ran on different ones
  (`della-h12n18` is a Xeon Platinum 8480+, the others Xeon Gold 6242), so
  projection times compare within a row, not along a column or along the
  time panel of the sweep figures. Within a row the one-sided projection
  takes 2.3, 2.6, 2.1, and 1.7 times less than the eigendecompositions at
  ranks 2, 5, 10, and 20 with the guard alone (1.8, 1.9, 1.6, and 1.4 times
  less with the certificates), and 1.1, 2.6, and 3.0 times less at
  `n = 100, 200, 400` (0.9, 1.9, and 2.0 with the certificates: at `n = 100`
  the certified projection is slower than the eigendecomposition).
- The certified method takes between 1.0% fewer and 3.9% more outer
  iterations than exact proximal ADMM (median 0.0%, 0.3%, and 2.1% more at
  `sigma = 0.1`, 0.5, and 0.9).

Against the local run above: the counts agree in every median of the tables;
individual runs have the same outer iterations in 196 of 324 cases and the
same products in 157 (another BLAS, tests close to their thresholds). The
gains in projection time are smaller on Della than on the workstation (3.0
against 5.1 times at `n = 400` with the guard alone).
