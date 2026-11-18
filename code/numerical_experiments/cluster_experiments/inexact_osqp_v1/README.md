# inexact_osqp_v1: the OSQP proposals of the paper on the LASSO

The user asked (2026-11-17) for a trial, like the earlier ones, of the
proposals of the subsection "OSQP with an inexact quadratic solve"
(`tex/General_inexactness.tex`, `sec:osqp`) on the LASSO problems of the
earlier experiments: the heuristic for `rho` and `tau`, the inexactness and
stride heuristics, and several inner solvers. The method, its solvers, and
the heuristics are in `../inexact_osqp/README.md`; this campaign is the list
of tasks in `studies.txt`, one study and one instance per line, one Slurm
array task each.

The LASSO instances are those of `studies_v1` and `studies_v2`: the
`random_normal` design (`random.json`, a copy of `studies_v2/random.json`),
100,000 by 50,000 with 20 entries per row, column-normalized, a planted
1%-sparse signal plus noise, and `lambda = 0.01 ||D'b||_inf`; seeds 0 to 9
(the same ten instances). The lifted QP has 200,000 variables and 200,000
constraint rows; OSQP's direct solve fails to factorize it, so one study
shrinks the design to 10,000 by 5,000, where OSQP runs.

| Tasks | Study | Design | Inner solver | `theta` | Groups |
| --- | --- | --- | --- | --- | --- |
| 0-9 | `full_gmres_schur` | 100,000 x 50,000 | GMRES, Schur complement | 1.6 | all |
| 10-19 | `full_gmres_kkt` | 100,000 x 50,000 | GMRES, rescaled KKT system | 1.6 | all but OSQP |
| 20-29 | `full_cg_schur` | 100,000 x 50,000 | CG, Schur complement | 1.6 | all but OSQP |
| 30-39 | `full_nystrom_schur` | 100,000 x 50,000 | Nystrom-PCG (rank 128), Schur complement | 1.6 | exact, `sigma`, stride |
| 40-49 | `full_gmres_schur_theta1` | 100,000 x 50,000 | GMRES, Schur complement | 1.0 | all but OSQP |
| 50-59 | `small_gmres_schur` | 10,000 x 5,000 | GMRES, Schur complement | 1.6 | all, OSQP runs |

Per instance (the configurations of `inexact_osqp/run.py`): the near-exact
solve (OSQP's own iteration, reordered, with the linear system solved to
rounding); the OSQP package, with its defaults and at the chosen pair (full
size: recorded as `setup_failed`); the `(rho, tau)` grid
`{0.01, 0.1, 1, 10, 100}^2` (the grid of the earlier OSQP `rho` sweeps) at
`sigma = 0.1`, `s = 1`; the `(rho, tau)` heuristic with the reference and with
the pilot distance; the `sigma` sweep `{0.01, 0.03, 0.1, 0.2}` (and 0.5, 0.9
at `theta = 1`; `sigma < 0.25` at `theta = 1.6`) with `sigma*`; the stride
sweep `{1, 2, 5, 10, 20}` at `sigma = 0.1` with `s*`; and all three
heuristics jointly, with either distance. Nystrom-PCG has no verified
constants, so it runs only the sweeps, at the pair chosen for CG. Every run
stops at `||zeta||_H <= min(eps/sqrt(tau), sqrt(rho) eps)` with
`eps = 1e-8`, which certifies `||h|| <= 1e-8` and `||Ax - zbar|| <= 1e-8`
whatever the pair, or at 600 s of algorithm time (as `sdp` and the earlier
studies, the diagnostics run with the clock paused), 50,000 outer
iterations, or `10^6` inner iterations.

What the campaign answers:

- **`(rho, tau)`**: does the minimizer of the predicted work `W` land near the
  measured best of the grid (`heuristics.csv`: rank and ratio), and does `W`
  order the grid as the measurements do (Spearman correlation)? Does the
  pilot distance choose the same pair as the reference distance?
- **`sigma*` and `s*`**: against the best `sigma` and stride of their sweeps,
  in inner iterations and in seconds.
- **All three**: against the best inexact run of the instance, the
  near-exact solve, and, on the small design, OSQP.
- **Solvers**: KKT GMRES against Schur GMRES and CG (the paper compares their
  worst-case factors, `alpha_S < alpha`), and Nystrom-PCG against CG.
- **Relaxation**: `theta = 1.6` (OSQP's default) against `theta = 1`, where
  larger `sigma` are admissible.
- **Theory**: the relaxed one-step decrease, the outer bound, and the
  per-step and total inner work bounds hold on every run (`summary.csv`).

```bash
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync up --config slurm/inexact_osqp_v1.env --dry-run
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py submit slurm/inexact_osqp.slurm \
  --config slurm/inexact_osqp_v1.env --cpus 1 --mem 4G --time 06:00:00 --array 0 \
  --job-name rnla-iosqp_v1 \
  --export STUDIES=inexact_osqp_v1/studies.txt --export RESULTS=results/inexact_osqp_v1
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync down --config slurm/inexact_osqp_v1_results.env
uv run python -m inexact_osqp.summarize --results-dir results/inexact_osqp_v1
uv run python -m plots.inexact_osqp --results-dir results/inexact_osqp_v1
```

`slurm/inexact_osqp_v1.env` uploads only `inexact_osqp/`, `inexact_osqp_v1/`,
and `slurm/inexact_osqp*`; the code of the earlier campaigns on Della is not
touched. The trial imports `studies/problems.py` (identical to the archived
`releases/studies_r1` copy) and the sealed `releases/regression_v9`, both
already on Della. Sizing and the launch record: `LAUNCH_STATUS.md`.
