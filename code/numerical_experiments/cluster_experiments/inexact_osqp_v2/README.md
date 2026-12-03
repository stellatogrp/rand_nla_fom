# inexact_osqp_v2: the OSQP proposals of the paper on the LASSO, as reviewed

The campaign of `../inexact_osqp_v1/README.md` (same studies, instances, and
grids: the user's request of 2026-11-17 for a trial of the proposals of
`tex/General_inexactness.tex`, `sec:osqp`, on the LASSO of the earlier
studies) with the code after the adversarial review of 2026-11-17/18. The
`v1` pilot ran the code before the review, so its results are kept for
sizing only; the measurement rules changed (`../inexact_osqp/README.md`,
"Measurement rules"):

- every method counts as converged only at the first pass of one common,
  parameter-independent KKT test (the natural-map residual of the
  multiplier it certifies, Euclidean norms, `eps = 1e-8`), evaluated at one
  cadence for every method (`--kkt-every 25`: every 25th accepted pair or
  pass of the paper's terminal test for inexact OSQP, every 25 iterations
  for OSQP, run in chunks from its own iterate);
- one setup-inclusive budget for every method (600 s, OSQP's matrices and
  factorization included; 50,000 outer iterations; inner budgets capped
  inside each stride; the deadline checked inside strides and before any
  acceptance); OSQP at the heuristic pair runs the paper's scalar-`rho`
  iteration (`osqp_fixed`, tested against it);
- three OSQP rows where OSQP runs: `osqp`, OSQP's default iteration (its
  adaptive `rho` every 50 iterations included, reproduced exactly across
  the chunks) stopped by the common test; `osqp_untouched`, OSQP with
  nothing changed but the tolerance and the budgets, stopping on its own
  test first and resumed only if that stop fails the common test; and
  `osqp_fixed`. The untouched row and OSQP's own schedule in `osqp` were
  added on 2026-11-18 after the review had cleared, at the user's request
  (`LAUNCH_STATUS.md`), and reviewed again;
- parameter-selection time charged to every run that uses a heuristic's
  output (`||D||`, searches, `sigma*`, calibration of `c_in` and of
  `c_test` including forming the iterate, the pilot run);
- the theory checks come from an untimed deterministic replay, describe the
  timed run only, and are reported as passed, failed, not applicable, or
  missing, never conflated; the reference solution is validated as a KKT
  point to `1e-3 eps` first;
- one timing environment per instance (no resume elsewhere, no time ratio
  across environments) and one provenance per study (no aggregation across
  settings or sources); interrupted writes are repaired before a resume.

| Tasks | Study | Design | Inner solver | `theta` | Groups |
| --- | --- | --- | --- | --- | --- |
| 0-9 | `full_gmres_schur` | 100,000 x 50,000 | GMRES, Schur complement | 1.6 | all |
| 10-19 | `full_gmres_kkt` | 100,000 x 50,000 | GMRES, rescaled KKT system | 1.6 | all but OSQP |
| 20-29 | `full_cg_schur` | 100,000 x 50,000 | CG, Schur complement | 1.6 | all but OSQP |
| 30-39 | `full_nystrom_schur` | 100,000 x 50,000 | Nystrom-PCG (rank 128), Schur complement | 1.6 | exact, `sigma`, stride |
| 40-49 | `full_gmres_schur_theta1` | 100,000 x 50,000 | GMRES, Schur complement | 1.0 | all but OSQP |
| 50-59 | `small_gmres_schur` | 10,000 x 5,000 | GMRES, Schur complement | 1.6 | all, OSQP runs |

The instances are seeds 0 to 9 of the `random_normal` design of
`studies_v1`/`studies_v2` (`random.json`, a copy of `studies_v2/random.json`);
what each study runs and what the campaign answers are as in
`../inexact_osqp_v1/README.md`.

Sizing from the `v1` pilot (seed 0 of each study, pre-review code, Della CPU
nodes, at most 1.3 GB reported): the `slurm` helper suggested 3:40, 4:40,
3:25, 0:25, 2:15, and 0:50 for tasks 0, 10, 20, 30, 40, and 50. The reviewed
code adds the untimed replays and the KKT tests, so every task asks for
8 hours and 4 GB, one core, at most 8 at a time, to be revised from the
`v2` pilot's `stats` (job 17861868, tasks 0, 10, 20, 30, 40, and 50, 12
hours each). The pilot's tasks belong to the campaign; the rest leaves them
out, since a seed already timed on one node is not resumed on another.

```bash
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync up --config slurm/inexact_osqp_v2.env --dry-run
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py submit slurm/inexact_osqp.slurm \
  --config slurm/inexact_osqp_v2.env --cpus 1 --mem 4G --time 08:00:00 \
  --array 1-9,11-19,21-29,31-39,41-49,51-59%8 --job-name rnla-iosqp_v2 \
  --export STUDIES=inexact_osqp_v2/studies.txt --export RESULTS=results/inexact_osqp_v2
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync down --config slurm/inexact_osqp_v2_results.env
uv run python -m inexact_osqp.summarize --results-dir results/inexact_osqp_v2
uv run python -m plots.inexact_osqp --results-dir results/inexact_osqp_v2
```

A task that times out resumes where it stopped only on the same node
(timing environment); elsewhere, resubmit it with `--export EXTRA=--force`,
which reruns its seed from scratch. Launch record: `LAUNCH_STATUS.md`.
