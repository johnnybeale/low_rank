#!/bin/bash
# Step 3: constrained kinetic resolution on the Xtrapol8 FoFo maps (crmx-proc environment)
#SBATCH --job-name=fofo_analyse
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source /sf/daq/source-conda
conda activate /sf/cristallina/config/python/.pixi/envs/crmx-proc
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg
python analyse.py
