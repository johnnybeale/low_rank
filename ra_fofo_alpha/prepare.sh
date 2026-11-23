#!/bin/bash
# Step 1: error-free TtCarH series (cleaned models, starts dark, 28 delays, 1.5 A, 30 % activation)
# -> ../pdb_modelling/f0.30_clean_darkstart/{mtz/, sf.npz}
#SBATCH --job-name=fofo_prepare
#SBATCH --partition=hour
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source /sf/daq/source-conda
conda activate /sf/cristallina/config/python/.pixi/envs/crmx-proc
export MPLBACKEND=Agg
cd ../pdb_modelling
F_ACT=0.3 DARK_START=1 STATE_SET=states_clean python populations.py
F_ACT=0.3 DARK_START=1 STATE_SET=states_clean python simulate.py
ls f0.30_clean_darkstart/mtz | wc -l
