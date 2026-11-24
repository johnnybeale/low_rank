# Fixed beamtime: more delays or better data per delay?

Runs `pdb_modelling/grid_check.py --grid beamtime` as a SLURM array (280 points × 10 replicates). The simulation is the one in `ra_quality_grid`: TtCarH, 30 % activation, PDB-median crystal with donor errors, analysed as q-weighted FoFo maps and ΔF/σ.

**Budget.** The total number of patterns b is in units of N_ref, the number of patterns that gives one dataset the donor quality (noise level k = 1).

**Collection.** Dark and light patterns are interleaved 1:1, so the dark pools half of all patterns and each of the n delays gets b/(2n). With σ ∝ 1/√patterns:

  k_dark = √(2/b),  k_light = √(2n/b)

| Varied | Values |
| --- | --- |
| budget b (× N_ref) | 4, 8, 16, 32, 64, 128, 256 |
| delays n | 8, 10, 14, 20, 28, 40, 60, 80 |
| resolution | 1.0, 1.5, 2.0, 2.5, 3.0 Å |

**Converting to hours.** N_ref comes from measured data: it is the number of patterns at which a dark-vs-dark Riso matches the simulated noise-only Riso at k = 1 (the noise-level table in `ra_quality_grid`; about 5.5 % at 2.0 Å). Hours = b × N_ref / patterns per hour. For example, with N_ref = 100k and 45k patterns/h, 3 days = 3.24M patterns, b ≈ 32.

```
cd ra_beamtime
sbatch --array=0 submit.sh     # test: the heaviest point (1.0 A, 80 delays)
sbatch submit.sh               # all 280 (finished seeds are skipped)
python ../pdb_modelling/grid_check.py --grid beamtime --list
```

Results: `results/<point>/<seed>.json` (point `d<d>_f0.30_n<n>_b<b>`).
