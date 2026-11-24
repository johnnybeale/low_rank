#!/bin/bash
# SLURM array: one element = one grid point of pdb_modelling/grid_check.py (10 noisy replicates,
# plus an error-free reference for the occupancy and delay grids). 125 points.
#   sbatch submit.sh                 (from this folder)
#   sbatch --array=0 submit.sh       (test: the heaviest point, 1.0 A with 40 delays)
# Resubmitting is safe: finished tasks are skipped.
#SBATCH --job-name=carh_grid
#SBATCH --array=0-124%60
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --partition=day
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs results

# shared Cristallina processing environment (pixi, deployed by autodeploy)
source /sf/daq/source-conda
conda activate /sf/cristallina/config/python/.pixi/envs/crmx-proc

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export MPLBACKEND=Agg
export GRID_OUT="$PWD/results"
echo "host $(hostname)  job ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-}  start $(date)  python $(which python)"
python ../pdb_modelling/grid_check.py --job "${SLURM_ARRAY_TASK_ID}"
echo "end $(date)"
