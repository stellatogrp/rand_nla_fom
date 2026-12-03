#!/bin/bash
# One task of a parameter-selection campaign (osqp_selection/run.py): one line
# of a task list, one study and one seed. Submit through the slurm skill as an
# array over the lines (task i runs line i + 1), exporting
#   STUDIES   <campaign>/studies.txt   the arguments of osqp_selection.run, one per line
#   RESULTS   results/<campaign>
# Each seed writes its own <study>/seed<k>/ tables and appends each timing as
# it finishes, so a resubmitted task skips the timings already in its
# runs.csv; it resumes only in the same timing environment (node). Elsewhere,
# rerun the seed from scratch by also exporting EXTRA=--force (appended to
# the line).
#SBATCH --job-name=rnla-osqp-sel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x-%A_%a.out
#SBATCH --error=slurm/logs/%x-%A_%a.err

source "${SLURM_SUBMIT_DIR}/slurm/common.sh"
STUDIES="${STUDIES:?export STUDIES=<campaign>/studies.txt}"
RESULTS="${RESULTS:?export RESULTS=results/<campaign>}"
TASK="${SLURM_ARRAY_TASK_ID:?submit as an array, even for one task}"
if ! [ -f "$STUDIES" ]; then echo "missing $STUDIES" >&2; exit 2; fi
line="$(sed -n "$((TASK + 1))p" "$STUDIES")"
if [ -z "$line" ]; then echo "no task $TASK in $STUDIES" >&2; exit 2; fi
read -ra arguments <<< "$line"
read -ra extra <<< "${EXTRA:-}"
"$PY" -m osqp_selection.run --results-dir "$RESULTS" "${arguments[@]}" "${extra[@]}"
