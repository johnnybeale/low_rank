# Constrained kinetic resolution on Xtrapol8 FoFo, with α from Xtrapol8

Error-free TtCarH series (cleaned models, starts dark, 28 delays 100 ps – 100 ms, 1.5 Å, 30 % activation). Each delay is run through Xtrapol8 against dark: plain FoFo, plain Fextr over an occupancy scan, and the occupancy estimated by difference-map maximisation. The constrained kinetic method then runs on the FoFo maps with α fixed to Xtrapol8's estimate, and is scored against the truth. For comparison it also runs with the minimal-α rule and with the true activation, 0.3.

```
bash submit.sh           # prepare -> Xtrapol8 array (28) -> analyse, chained with SLURM dependencies
```

| Step | Script | Environment | Output |
| --- | --- | --- | --- |
| 1 | `prepare.sh` | crmx-proc | `../pdb_modelling/f0.30_clean_darkstart/{mtz/, sf.npz}` |
| 2 | `x8_array.sh` (array 0–27) | `module use MX; module load phenix/1.21.1-5286 ccp4/8.0 Xtrapol8/1.2.9` | `x8/<delay>/`: `run.log`, `x8out/` (FoFo, scaled and Fextr MTZs; CCP4 maps deleted to save space) |
| 3 | `analyse.sh` | crmx-proc | `results/occupancy_per_delay.csv`, `results/summary.json`, `results/fofo_alpha.png` |

- **Occupancy scan:** `OCC` in `x8_array.sh` (default 0.05–1.0). Override with `sbatch --export=ALL,OCC=... x8_array.sh`.
- **Rerunning:** a finished delay has `x8/<delay>/done`; resubmitting the array skips it.
- **Scales:** Xtrapol8 puts the data on its own absolute scale (about 1.95× the input amplitudes). The dark map is put on that scale, so extrapolated maps are dark + FoFo/occupancy, as in Xtrapol8.
