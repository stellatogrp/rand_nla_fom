# studies_v4: choosing the parameters of inexact OSQP beforehand

The user's request of 2026-12-03: measure, on the LASSO of the earlier
studies and with their data source and setup, the effect of optimizing
`rho` and `tau` beforehand (the paragraph "Selecting `rho` and `tau` for
total GMRES work" of `tex/General_inexactness.tex`, `sec:osqp`) against
fixing them a priori, and compare choosing all the parameters jointly, at
once, with choosing them separately and with fixing them a priori.

The method with a pair `(rho, tau)` is the OSQP form of the paper, which the
`studies` package of `studies_v1` to `studies_v3` does not implement (its
ADMM has the single parameter `c` of the subproblem `(Q + cI) x = r`). So
this campaign is labelled as the next of
the studies, with their instances, and runs the reviewed implementation of
`../inexact_osqp/` through the new package
[`../osqp_selection/`](../osqp_selection/README.md), in the task-list format
of `../inexact_osqp_v2/` rather than through `studies.campaign`.

| Tasks | Study | Design | Inner solver | `theta` |
| --- | --- | --- | --- | --- |
| 0-9 | `full_gmres_schur` | 100,000 x 50,000 | GMRES, Schur complement | 1.6 |
| 10-19 | `full_gmres_kkt` | 100,000 x 50,000 | GMRES, rescaled KKT system | 1.6 |
| 20-29 | `full_cg_schur` | 100,000 x 50,000 | CG, Schur complement | 1.6 |

The instances are seeds 0 to 9 of the `random_normal` design of
`studies_v1`/`studies_v2` (`random.json`, a copy of `studies_v2/random.json`),
`lambda = 0.01 ||D'b||_inf`, as in `inexact_osqp_v2`, with its stopping rule
and budgets: the common KKT test at `eps = 1e-8` every 25 accepted pairs,
600 s per run setup included, 50,000 outer and `10^6` inner iterations. The
three inner solvers are those with verified contraction constants, which
every rule needs.

One task is one instance of one study, on one node. It runs, in this order
(`../osqp_selection/run.py`):

| Rows | `(rho, tau)` | `sigma` | `s` |
| --- | --- | --- | --- |
| `exact` | 1, 1 | near-exact solve | 1 |
| `apriori` | 1, 1 | 0.1 | 1 |
| `sigma_only`, `stride_only` | 1, 1 | `sigma*` or 0.1 | 1 or `s*` |
| `rho_tau_oracle`, `rho_tau_pilot` | the paper's rule | 0.1 | 1 |
| `separate_*` | the rule | then `sigma*` | then `s*` |
| `alternating_*` | the three rules alternated to a fixed point | | |
| `joint_*` | one minimization of the cost bound over all three | | |
| `joint_theta_*` | the same with `theta` free in `(0, 2)` | | |
| `exact_osqp`, `apriori_osqp` | 0.1, `1e-6` (OSQP's defaults) | near-exact or 0.1 | 1 |
| `grid_rho<r>_tau<t>` | 0.01, 0.1, 1, 10, 100 squared | 0.1 | 1 |

`*` is `oracle` (the distance `d_H` from the reference solution, not
charged) or `pilot` (from a run at the a priori values to `1e-2`, charged).
Every row down to `apriori_osqp` is timed three times, round after round (a
run that did not converge or took 120 s or more only once); the grid, whose
slow corners run to the time limit, once, last. The a priori pair is a grid
pair, so that configuration is timed once more there (the timing noise).

What the campaign answers (`effects.csv` of `osqp_selection.summarize`,
paired per instance, in inner iterations, seconds, and seconds with the
parameter selection):

- `(rho, tau)` beforehand against a priori: `rho_tau_*` against `apriori`
  (the unit pair, natural for these normalized designs), against
  `apriori_osqp` (OSQP's defaults), against the median grid pair (a pair
  fixed without knowledge of the problem), and against the best grid pair
  (hindsight); and whether the bound `W` ranks the grid pairs as the
  measurements do (`agreement.csv`);
- separately against jointly: `joint_*` against `separate_*` and
  `alternating_*`, each against `apriori`, and what each rule adds alone
  (`sigma_only`, `stride_only`, `separate_*` against `rho_tau_*`);
- whether the bound's choice of `theta` helps (`joint_theta_*` against
  `joint_*`);
- the oracle against the pilot distance, and every strategy against the
  near-exact inner solve.

Sizing: one core, 4 GB, 12 hours per task, at most 8 at a time. The pilot
(seed 0 of each study, tasks 0, 10, and 20) ran 2 h 37 min (CG), 2 h 42 min
(GMRES on the Schur complement), and 3 h 51 min (GMRES on the KKT system,
2.3 GB reported) at 99% CPU efficiency. The 12 hours of the pilot are kept
for the rest: identical runs took a median 1.7 times longer on a loaded node
in `studies_v2`, and a seed that times out is rerun from scratch, since a
seed already timed on one node is not resumed on another. The pilot's tasks
belong to the campaign, and the rest leaves them out for the same reason.

```bash
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync up --config slurm/studies_v4.env --dry-run
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync up --config slurm/studies_v4.env
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py submit slurm/osqp_selection.slurm \
  --config slurm/studies_v4.env --cpus 1 --mem 4G --time 12:00:00 \
  --array 0,10,20 --job-name rnla-studies_v4 \
  --export STUDIES=studies_v4/studies.txt --export RESULTS=results/studies_v4
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py submit slurm/osqp_selection.slurm \
  --config slurm/studies_v4.env --cpus 1 --mem 4G --time 12:00:00 \
  --array 1-9,11-19,21-29%8 --job-name rnla-studies_v4 \
  --export STUDIES=studies_v4/studies.txt --export RESULTS=results/studies_v4
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync down --config slurm/studies_v4_results.env
uv run python -m osqp_selection.summarize --results-dir results/studies_v4
uv run python -m plots.osqp_selection --results-dir results/studies_v4
```

`submit` validates first (`sbatch --test-only`) and submits only with
`--yes`, after the user's approval. The sync config uploads this campaign's
files only (`osqp_selection/`, `studies_v4/`, `slurm/osqp_selection.slurm`,
`slurm/studies_v4*.env`); `inexact_osqp/`, `studies/`, and the sealed engine
are already on Della. Every study records the SHA-256 of the sources it ran
(`settings.json`, `source_sha256`: `osqp_selection/`, `inexact_osqp/`, and
`studies/problems.py`), to be compared with the local
`osqp_selection.run.source_hash()` after the pilot.

A task that times out resumes where it stopped only on the same node
(timing environment); elsewhere, resubmit it with `--export EXTRA=--force`,
which reruns its seed from scratch. Launch record and results (the campaign
completed on 2026-12-03, 10 seeds per study): `LAUNCH_STATUS.md`.
