# Occupancy, number of delays and data quality (donor errors)

Runs `pdb_modelling/grid_check.py` as a SLURM array, one element per grid point (125 points). The simulation is the one in `ra_inputs_check`: a PDB-median TtCarH crystal at d, with the measured errors of real PDB datasets (three donors per resolution). The analysis uses only the two inputs that work with realistic errors: q-weighted FoFo maps and ΔF/σ.

| Grid | Varied | Fixed |
| --- | --- | --- |
| occupancy | f = 5, 10, 15, 20, 30, 50, 75, 100 % × d = 1.0–3.0 Å | 28 delays, k = 1 |
| delays | 6, 8, 10, 14, 20, 28, 40 delays × d | f = 30 %, k = 1 |
| noise | k = 0.5, 1, 2, 3, 4, 6, 8 × d | f = 30 %, 28 delays |
| occ_noise | f = 5–100 % × k = 0.5–8, at 2.0 Å | 28 delays |

- **Noise level k** multiplies every σ, which corresponds to about k² fewer photons. Each seed's noise draws are kept and only scaled, so the noise levels are directly comparable.
- **Each point** runs 10 noisy replicates (seed s uses donor s mod 3). The occupancy and delay grids also get an error-free reference (seed −1).
- **Data quality** is recorded for every result: Riso light vs dark (signal), Riso dark vs dark (noise only), and total χ.

```
cd ra_quality_grid
sbatch --array=0 submit.sh     # test: the heaviest point (1.0 A, 40 delays)
sbatch submit.sh               # all 125 (finished seeds are skipped)
python ../pdb_modelling/grid_check.py --list   # array index -> grid point
```

Results: `results/<point>/<seed>.json`.
