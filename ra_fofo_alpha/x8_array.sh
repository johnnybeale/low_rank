#!/bin/bash
# Step 2: Xtrapol8 for each delay against dark: plain FoFo, plain Fextr over an occupancy
# scan, occupancy estimated by difference-map maximisation.  One array element per delay.
#SBATCH --job-name=fofo_x8
#SBATCH --array=0-27
#SBATCH --partition=day
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
HERE=$(pwd)
DATA=$(cd ../pdb_modelling/f0.30_clean_darkstart && pwd)
PDB=$(cd ../pdb_modelling/states_clean && pwd)/dark.pdb
OCC=${OCC:-"0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.60,0.70,0.80,0.90,1.00"}

export MPLBACKEND=Agg                  # Xtrapol8 plots: no display on compute nodes
module use MX
module load phenix/1.21.1-5286 ccp4/8.0 Xtrapol8/1.2.9
FEXTR=$XTRAPOL8_DIR/bin/Fextr.py
[ -f "$FEXTR" ] || FEXTR=$XTRAPOL8_DIR/Fextr.py

mapfile -t DELAYS < <(ls "$DATA"/mtz/t*.mtz | sort)
TRIG=${DELAYS[$SLURM_ARRAY_TASK_ID]}
NAME=$(basename "$TRIG" .mtz)
RUN=$HERE/x8/$NAME
OUT=$RUN/x8out                          # Xtrapol8 creates this itself
if [ -f "$RUN/done" ]; then echo "$NAME already done"; exit 0; fi
rm -rf "$OUT"; mkdir -p "$RUN"
cat > "$RUN/input.phil" <<PHIL
input {
  reference_mtz = "$DATA/mtz/dark.mtz"
  triggered_mtz = "$TRIG"
  reference_pdb = "$PDB"
  high_resolution = None
  low_resolution = None
}
occupancies {
  list_occ = $OCC
}
scaling {
  b_scaling = no *isotropic anisotropic
}
f_and_maps {
  fofo_type = qfofo *fofo kfofo
  f_extrapolated_and_maps = qfextr *fextr kfextr qfgenick fgenick kfgenick qfextr_calc fextr_calc kfextr_calc
  negative_and_missing = *truncate_and_fill truncate_no_fill fref_and_fill fref_no_fill fcalc_and_fill fcalc_no_fill keep_and_fill keep_no_fill reject_and_fill reject_no_fill zero_and_fill zero_no_fill
}
map_explorer {
  occupancy_estimation = *difference_map_maximization difference_map_PearsonCC distance_analysis
}
refinement {
  run_refinement = False
}
output {
  outdir = "$OUT"
  open_coot = False
  generate_fofo_only = False
}
PHIL
echo "host $(hostname)  $NAME  start $(date)"
cd "$RUN"
phenix.python "$FEXTR" input.phil > run.log 2>&1
grep -E "Difference map (maximization|PearsonCC): Best alpha" run.log || true
# keep the log, FoFo / scaled / Fextr MTZs; drop the large CCP4 maps (one per occupancy)
find "$OUT" -name "*.ccp4" -delete
du -sh "$OUT"
touch "$RUN/done"
echo "end $(date)"
