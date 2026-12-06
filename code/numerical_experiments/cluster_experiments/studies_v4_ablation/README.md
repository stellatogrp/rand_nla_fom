# studies_v4_ablation: the cost of choosing the parameters, one change at a time

The user's request of 2026-12-03, after `studies_v4`: "Run an ablation study
on options 1-6 and compare the effects of each (one at a time). As a 7th
option, compare using PROPACK with the increased iteration limit." The
options are the ways to speed up the parameter selection listed after
`studies_v4`, where selecting `(rho, tau, sigma, s)` beforehand cost 0.9 to
1.2 times a whole run at the a priori values.

The instances, the inner solvers, the stopping rule, and the budgets are
those of `studies_v4` (`studies.txt` is its task list, `random.json` its data
source; `tests/test_osqp_ablation.py` checks both). The runner is
[`../osqp_ablation/run.py`](../osqp_ablation/run.py); its docstring defines
every variant.

| Tasks | Study | Inner solver |
| --- | --- | --- |
| 0-9 | `full_gmres_schur` | GMRES, Schur complement |
| 10-19 | `full_gmres_kkt` | GMRES, rescaled KKT system |
| 20-29 | `full_cg_schur` | CG, Schur complement |

The baseline is the selection of `studies_v4` with the pilot distance and the
joint rule: `||D||` by ARPACK to machine precision, a pilot run to `1e-2`, a
calibration of 30 samples of 10 inner iterations. Each variant changes one
thing:

| Option | Variant | Change |
| --- | --- | --- |
| 1 | `calibration_short` | 5 samples of 3 inner iterations |
| 1 | `calibration_none` | no calibration: a check costs an inner iteration |
| 2 | `norm_loose` | ARPACK at tolerance 0.1, the estimate inflated by 5% |
| 3 | `pilot_loose` | pilot run to 1 instead of `1e-2` |
| 4 | `warm_start` | the run starts from the pilot's pair instead of zero |
| 5 | `stride_alone` | only the stride is chosen: no pilot run |
| 6 | `path_*` | the selection reused on the design with another `lambda` |
| 7 | `norm_propack` | `||D||` by PROPACK, iteration limit 1,000 |
| 1, 2, 3 | `combined` | the three cheaper steps together |

Option 4 needs a run that starts from a given point: `inexact_osqp.drs.solve`
gained the optional argument `start` (default: the zero start, unchanged). The
pilot's primal-dual pair `(x, y)` becomes the state `W = (x, A x - y / rho)`,
which is the fixed point when the pair is a solution, for every `rho`. The
rules still see the distance from zero, so the choice is the baseline's.

Option 6 solves the same design and response with `lambda` times 10, 3, and
0.3. On each, `path_fresh` pays the whole selection again, `path_reuse_setup`
reuses the norm and the two costs (which do not depend on `lambda`) and pays
a pilot run, and `path_reuse_all` also reuses the parameters chosen on the
instance itself and pays nothing.

Every step and every run is timed three times, round after round; a variant
is charged the median of each step it uses and compared, within the instance,
with the a priori run and with the baseline (`osqp_ablation.summarize`:
`ablation.csv`, `effects.csv`, `steps.csv`). No reference solution is needed.

```bash
# On a workstation (one host, results/studies_v4_ablation_laptop):
uv run python -m osqp_ablation.run --allow-local --name full_gmres_schur \
  --solver gmres_schur --theta 1.6 --dataset-spec studies_v4_ablation/random.json \
  --dataset random_normal --eps 1e-8 --time-limit 600 --seeds 0 1 2 3 4 5 6 7 8 9 \
  --results-dir results/studies_v4_ablation_laptop
uv run python -m osqp_ablation.summarize --results-dir results/studies_v4_ablation_laptop
uv run python -m plots.osqp_ablation --results-dir results/studies_v4_ablation_laptop
# The selection as a process and each step's share of its time
# (selection_process.{png,pdf}; several directories give one group each):
uv run python -m plots.osqp_selection_process \
  --results-dir results/studies_v4_ablation_laptop --label Workstation
# What each option changes and its effect (ablation_effects.{png,pdf}):
uv run python -m plots.osqp_ablation_effects --results-dir results/studies_v4_ablation_laptop

# On Della (results/studies_v4_ablation), after the user's approval of each submit:
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync up --config slurm/studies_v4_ablation.env --dry-run
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync up --config slurm/studies_v4_ablation.env
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py submit slurm/osqp_ablation.slurm \
  --config slurm/studies_v4_ablation.env --cpus 1 --mem 4G --time 03:00:00 \
  --array 0,10,20 --job-name rnla-studies_v4_abl \
  --export STUDIES=studies_v4_ablation/studies.txt --export RESULTS=results/studies_v4_ablation
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync down --config slurm/studies_v4_ablation_results.env
```

The sync config uploads this campaign's files and `inexact_osqp/drs.py` only.
With the new argument in `drs.py`, the source hash stored in the settings of
`studies_v4` and `inexact_osqp_v2` no longer equals the current sources'; a
run without `start` executes the same statements as before.

A tenth variant, options 1, 2, 3, and 4 together, was added to the runner on
2026-12-06; it is measured in
[`../studies_v4_ablation_v2`](../studies_v4_ablation_v2/README.md). With it
the runner's sources changed, so a rerun into this campaign's results
directories is refused (`LAUNCH_STATUS.md`).

Record and results: `LAUNCH_STATUS.md`.
