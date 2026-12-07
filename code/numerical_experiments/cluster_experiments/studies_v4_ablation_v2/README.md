# studies_v4_ablation_v2: the ablation with options 1, 2, 3, and 4 together

The user's request of 2026-12-05, after `studies_v4_ablation`: "Add one more
study testing options 1,2,3, and 4 together." This campaign is
[`../studies_v4_ablation`](../studies_v4_ablation/README.md) (its README has
the design and the options) with a tenth variant:

| Option | Variant | Selection | Run |
| --- | --- | --- | --- |
| 1, 2, 3 | `combined` | short calibration, loose norm, loose pilot run | from zero |
| 1, 2, 3, 4 | `combined_warm` | the same, with the same choice | from the pair of that pilot run |

`combined_warm` pays the three cheaper steps of `combined`, takes the
parameters `combined` chooses (the rules see the distance from zero), and
starts the run from the primal-dual pair `(x, y)` of the pilot run it paid
for, the loose one (stopped at 1 instead of `1e-2`), as the state
`W = (x, A x - y / rho)`. `warm_start` (option 4 alone) does the same to the
baseline with the pilot run to `1e-2`. So `combined_warm` against `combined`
is option 4 on top of options 1, 2, and 3, with the same parameters and
another start.

Why another campaign and not one more seed table: a variant is a line of
`osqp_ablation/run.py`, whose hash every study's settings store, so the
results of `studies_v4_ablation` cannot be extended. All ten variants (and
option 6) are timed again here, in one process per instance, so the new
variant is paired with the a priori run, the baseline, `combined`, and
`warm_start` of the same instance, and the nine variants of the first
campaign are measured a second time.

The instances, the inner solvers, the stopping rule, the budgets, and the
settings are those of `studies_v4_ablation` (`studies.txt` is the task list
of `studies_v4`, `random.json` its data source; `tests/test_osqp_ablation.py`
checks both):

| Tasks | Study | Inner solver |
| --- | --- | --- |
| 0-9 | `full_gmres_schur` | GMRES, Schur complement |
| 10-19 | `full_gmres_kkt` | GMRES, rescaled KKT system |
| 20-29 | `full_cg_schur` | CG, Schur complement |

```bash
# On a workstation (one host, results/studies_v4_ablation_v2_laptop). On a
# laptop: on AC power with the lid open; a change of the power mode or a sleep
# in the middle of a seed changes the speed between its rounds.
uv run python -m osqp_ablation.run --allow-local --name full_gmres_schur \
  --solver gmres_schur --theta 1.6 --dataset-spec studies_v4_ablation_v2/random.json \
  --dataset random_normal --eps 1e-8 --time-limit 600 --seeds 0 1 2 3 4 5 6 7 8 9 \
  --results-dir results/studies_v4_ablation_v2_laptop
uv run python -m osqp_ablation.summarize --results-dir results/studies_v4_ablation_v2_laptop
uv run python -m plots.osqp_ablation --results-dir results/studies_v4_ablation_v2_laptop
uv run python -m plots.osqp_ablation_effects --results-dir results/studies_v4_ablation_v2_laptop

# On Della (results/studies_v4_ablation_v2), after the user's approval of each submit:
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync up --config slurm/studies_v4_ablation_v2.env --dry-run
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync up --config slurm/studies_v4_ablation_v2.env
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py submit slurm/osqp_ablation.slurm \
  --config slurm/studies_v4_ablation_v2.env --cpus 1 --mem 4G --time 02:00:00 \
  --array 0,10,20 --job-name rnla-studies_v4_abl2 \
  --export STUDIES=studies_v4_ablation_v2/studies.txt \
  --export RESULTS=results/studies_v4_ablation_v2
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync down --config slurm/studies_v4_ablation_v2_results.env
uv run python -m osqp_ablation.summarize --results-dir results/studies_v4_ablation_v2
uv run python -m plots.osqp_ablation --results-dir results/studies_v4_ablation_v2
uv run python -m plots.osqp_ablation_effects --results-dir results/studies_v4_ablation_v2
uv run python -m plots.osqp_selection_process \
  --results-dir results/studies_v4_ablation_v2 results/studies_v4_ablation_v2_laptop \
  --label "Della cluster" Workstation
```

The figures draw a row only for a variant the campaign ran, so the results
of `studies_v4_ablation` still give their nine rows.

Record and results: `LAUNCH_STATUS.md`.
