# TtCarH time-resolved crystallography simulation

Simulated light-minus-dark (Fo−Fo) series built from the TtCarH cobalamin-binding-domain structures, used to test the constrained kinetic resolution in `../resolve.py` on real protein models.

| State | PDB | Deposited delay |
| --- | --- | --- |
| dark | 9S06 | — |
| I1 | 9S08 | 10 ns |
| I2 | 9S09 | 300 ns |
| I3 | 9S0A | 100 µs |
| I4 | 9S0B | 3 ms |
| I5 | 9S0J | 10 ms |

## Pipeline

| Step | Script | Output |
| --- | --- | --- |
| 1. Prepare states: 9S0J superposed per chain onto dark (different crystal batch), dark waters and dark B-factors for all states | `simulate.py` | `states/` |
| 1b. Optional cleaned states: dark everywhere except the cofactors and residues ≤ 8 Å from them that move > 0.75 Å RMS in ≥ 3 of 4 chains | `clean_states.py` | `states_clean/`, `states_clean/changed_residues.csv` |
| 2. Kinetic populations: sequential, optionally starting from dark | `populations.py` | `<run>/populations.{csv,png}` |
| 3. Ensembles (one altloc pair per state, occupancy = population) and error-free Fcalc to 1.5 Å with per-state bulk solvent | `simulate.py` | `<run>/ensembles/`, `<run>/mtz/`, `<run>/sf.npz` |
| 4. Fo−Fo maps with dark phases, masked; constrained kinetic resolution | `analyse.py`, `plot_analysis.py`, `oracle.py`, `show_maps.py` | `<run>/analysis_*.json`, `<run>/analysis.png` |
| 5. Light-minus-dark maps with Xtrapol8 (FoFo only), R_iso / CC_iso table | `run_xtrapol8.py`, `collect_fofo.py` | `<run>/xtrapol8_fofo/`, `<run>/difference_maps/` |

Settings are environment variables, read by `populations.py`:

| Variable | Meaning | Default |
| --- | --- | --- |
| `F_ACT` | activation fraction | 0.3 |
| `DARK_START` | `1` = all molecules start dark; I1 forms with lifetime `TAU_FORM` | 0 |
| `TAU_FORM` | I1 formation lifetime (s) | 1e-9 |
| `STATE_SET` | `states` or `states_clean` | `states` |

Outputs go to this folder for the defaults, and to `f<F_ACT>[_clean][_darkstart]/` otherwise. Example (the final run):

```
export F_ACT=1.0 DARK_START=1 STATE_SET=states_clean
../.venv/bin/python clean_states.py
../.venv/bin/python populations.py
../.venv/bin/python simulate.py
../.venv/bin/python analyse.py cofactor & ../.venv/bin/python analyse.py protein & wait
../.venv/bin/python plot_analysis.py
../.venv/bin/python run_xtrapol8.py --jobs 4      # needs Phenix 1.21, CCP4 8.0, Xtrapol8
../.venv/bin/python collect_fofo.py
```

## Runs

| Run | Models | Activation | Kinetics | Delays |
| --- | --- | --- | --- | --- |
| `.` (this folder) | deposited | 0.3 | starts in I1 | 25 (1 ns – 100 ms) |
| `f1.00/` | deposited | 1.0 | starts in I1 | 25 |
| `f1.00_clean_darkstart/` | cleaned | 1.0 | starts dark, τ_form 1 ns | 28 (100 ps – 100 ms) |

Results (cofactor mask; no measurement errors in any run):

| | 0.3, deposited | 1.0, deposited | 1.0, cleaned, starts dark |
| --- | --- | --- | --- |
| Lifetimes found (true 1 ns / 54.8 ns / 5.48 µs / 548 µs / 5.48 ms) | – / 55 ns / 5.46 µs / 576 µs / 5.39 ms | – / 55 ns / 5.52 µs / 796 µs / 5.11 ms | 0.97 ns / 54.4 ns / 5.49 µs / 638 µs / 5.22 ms |
| Population curves (cosine with truth) | 1.0000 | 0.998 | 0.9997 |
| Singular value after the 5th (nonlinearity) | 0.014 | 0.039 | 0.019 |
| Difference-map error (best possible from Fo−Fo) | 52% (52%) | 60% (60%) | 44% (44%) |
| Extrapolated map CC, I1–I5 (dark map alone) | 0.92–0.97 (0.81–0.93) | 0.91–0.97 (0.81–0.93) | 0.97–0.99 (0.85–0.95) |
| R_iso of pure states vs dark | 0.25–0.36 | 0.25–0.36 | 0.14–0.21 |

## What is in git

The repository holds the scripts, the models (`pdb/`, `states/`, `states_clean/`), the figures, `analysis_*.json`, `populations.csv` and `difference_maps/index.csv` (R_iso / CC_iso) for every run. It also holds the Xtrapol8 light-minus-dark `*_fofo.mtz` files for the final run.

Simulated MTZ files, ensembles, `sf.npz`, Xtrapol8 run folders and CCP4 maps (about 14 GB) are not tracked. Rerun the pipeline above to regenerate them.
