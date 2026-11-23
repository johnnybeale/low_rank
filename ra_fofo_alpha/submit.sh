#!/bin/bash
# Submit the three steps with dependencies:  bash submit.sh
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p logs
j1=$(sbatch --parsable prepare.sh)
j2=$(sbatch --parsable --dependency=afterok:$j1 x8_array.sh)
j3=$(sbatch --parsable --dependency=afterok:$j2 analyse.sh)
echo "prepare $j1 -> Xtrapol8 array $j2 -> analyse $j3"
