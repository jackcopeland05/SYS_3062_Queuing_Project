#!/bin/bash
# Runs one task of a study per array task (code_architecture.md, slurm/main.sbatch).
# Submit from the repository root; the array size comes from the study:
#   mkdir -p logs
#   N=$(conda run -n venmo_sim python -m venmo_sim.experiment inputs/studies/main.json --count)
#   sbatch --array=0-$((N-1))%40 slurm/main.sbatch inputs/studies/main.json
# Resubmit only missing tasks by adding --skip-existing after the study path.
#SBATCH --job-name=venmo
#SBATCH --partition=standard
#SBATCH --account=hsm_sie
#SBATCH --cpus-per-task=1
# Limits from Phase 3 checkpoint c (one full week, window/holiday): peak 1.9 GB, 18.5 min on the laptop.
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
STUDY=${1:?usage: sbatch --array=0-N slurm/main.sbatch inputs/studies/<name>.json [--skip-existing]}
shift
module load miniforge
conda run --no-capture-output -n venmo_sim \
    python -m venmo_sim.experiment "$STUDY" --task "$SLURM_ARRAY_TASK_ID" "$@"
