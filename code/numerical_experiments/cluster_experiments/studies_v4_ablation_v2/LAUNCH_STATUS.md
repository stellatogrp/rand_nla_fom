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
`studies_v4_ablation`, whose tasks took 6 to 21 minutes and at most 1.6 GB.
The campaign's files on Della are frozen until the job ends. The other 27
tasks (`--array 1-9,11-19,21-29%8`) need the user's approval after the
pilot's check.
