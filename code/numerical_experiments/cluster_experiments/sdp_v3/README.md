# sdp_v3: the one-sided projection against the rank of the solution

`sdp_v2` ran the one-sided, safeguarded projection on planted solutions whose
rank grows with the order (`n/10` up to `n = 120`, and 10 at `n = 200`). The
user asked (2026-11-14) for a rank sweep. Two sweeps of planted, strictly
complementary instances with `m = 300` constraints:

| Task | Study | `n` | Rank | `c` | Methods |
| --- | --- | --- | --- | --- | --- |
| 0 | `planted_n200_r2` | 200 | 2 | 3 | exact, two-sided, one-sided, certified |
| 1 | `planted_n200_r5` | 200 | 5 | 0.3 | same |
| 2 | `planted_n200_r10` | 200 | 10 | 0.3 | same |
| 3 | `planted_n200_r20` | 200 | 20 | 0.1 | same |
| 4 | `planted_n100_r5` | 100 | 5 | 1 | same |
| 5 | `planted_n400_r5` | 400 | 5 | 0.3 | exact, one-sided, certified |

- **Rank sweep** (tasks 0 to 3): ranks 2, 5, 10, and 20 at `n = 200`.
- **Order sweep** (tasks 4, 1, 5): `n = 100, 200, 400` at rank 5.

Every study runs three instances (seeds 0, 1, 2) with `sigma = 0.1, 0.5,
0.9`, 4 and 8 guard vectors, `rho = 1`, and `delta = 1e-6`, with the code of
`sdp_v2` unchanged. The two-sided pair runs alongside (block sizes 4 and 8)
except at `n = 400`.

`m = 300` satisfies, for every instance, the dimension counts that primal and
dual nondegeneracy require of a strictly complementary solution of rank `r`,
`r (r + 1) / 2 <= m <= n (n + 1) / 2 - (n - r)(n - r + 1) / 2` (for `n = 200`:
3 to 399 at rank 2, 210 to 3,810 at rank 20). TODO: check these counts against
Alizadeh, Haeberly, and Overton (1997) before citing them. The runs
themselves show whether the method converges to the planted solution
(`solution_error`, and the rank that exact proximal ADMM finds).

The penalty of each study is the best of the half-decade grid
`{0.03, 0.1, 0.3, 1, 3, 10}` for exact proximal ADMM on seed 0 (local scans,
2026-11-14; outer iterations to `delta = 1e-6`):

| Instance | 0.03 | 0.1 | 0.3 | 1 | 3 | 10 |
| --- | --- | --- | --- | --- | --- | --- |
| `n = 200`, rank 2 | | 13,128 | 4,334 | 1,447 | **1,177** | 3,073 |
| `n = 200`, rank 5 | 4,392 | 1,315 | **421** | 517 | | |
| `n = 200`, rank 10 | 2,027 | 623 | **370** | 1,236 | | |
| `n = 200`, rank 20 | 1,459 | **1,131** | 2,955 | 7,983 | | |
| `n = 100`, rank 5 | | 2,817 | 937 | **298** | 488 | |
| `n = 400`, rank 5 | | 1,266 | **424** | 1,333 | | |

The best penalty moves with the rank, so a single one would have confounded
the sweep with a badly tuned method at its ends.

```bash
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync up --config slurm/sdp_v3.env --dry-run
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py submit slurm/sdp_sanity.slurm \
  --config slurm/sdp_v3.env --cpus 1 --mem 4G --time 05:00:00 --array 0-5%2 \
  --job-name rnla-sdp_v3 --sbatch-arg=--exclude=della-h12n14,della-h12n15 \
  --export STUDIES=sdp_v3/studies.txt --export RESULTS=results/sdp_v3
python3 ~/.claude/skills/slurm/scripts/slurm_agent.py sync down --config slurm/sdp_v3_results.env
uv run python -m sdp.summarize --results-dir results/sdp_v3
uv run python -m plots.sdp --results-dir results/sdp_v3
uv run python -m plots.sdp --results-dir results/sdp_v3 --sweep rank \
  --study planted_n200_r2 --study planted_n200_r5 --study planted_n200_r10 --study planted_n200_r20
uv run python -m plots.sdp --results-dir results/sdp_v3 --sweep n \
  --study planted_n100_r5 --study planted_n200_r5 --study planted_n400_r5
```

Launch record: `LAUNCH_STATUS.md`.
