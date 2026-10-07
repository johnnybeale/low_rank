#!/bin/bash
# SLURM array: one array element = one grid point (its 10 replicates, run in sequence).
#   sbatch submit_ra.sh
# Resubmitting is safe: finished tasks are skipped.
#SBATCH --job-name=carh_resgrid
#SBATCH --array=0-101%50
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --partition=day
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# (check the partition name and limits on ra: sinfo -s ; adjust --partition/--time if needed)

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs

# shared Cristallina processing environment (pixi, deployed by autodeploy)
source /sf/daq/source-conda
conda activate /sf/cristallina/config/python/.pixi/envs/crmx-proc

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export MPLBACKEND=Agg
echo "host $(hostname)  job ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-}  start $(date)  python $(which python)"
python run_grid.py --job "${SLURM_ARRAY_TASK_ID}"
echo "end $(date)"
