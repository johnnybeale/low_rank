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

## Wilson B models for the donor simulations

The donor simulations use a common atomic B at each resolution. A proportional
control preserves the relative B values of individual atoms. See the
[five-resolution validation](wilson_validation/README.md) for the calibration,
the checks against measured diffraction data and the limitations. From the
repository root, `python -m pdb_modelling.validate_wilson` repeats the checks
without simulating kinetics.

The [paired kinetic comparison](wilson_kinetics/README.md) covers all five
resolution limits for both models. The [sampling and noise comparison](wilson_design/README.md)
uses uniform B for the three-day experiment, the fixed-precision delay
series and the increased-uncertainty series. The original results and manuscript figures
are unchanged. The input and grid drivers place new runs in separate
`uniform/` and `proportional/` subdirectories.
Set `CARH_B_MODEL=proportional` for the control.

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

## Sweeps: number of delays, activation, resolution (`sweep.py`)

The baseline is the cleaned models starting from dark, 28 log-spaced delays from 100 ps to 100 ms, 30% activation, 1.5 Å and the cofactor mask. Each sweep varies one parameter. Every point is scored the same way:

- **Worst lifetime error and worst population error.**
- **Difference-map CC with the true Δρ,** and the best CC possible from the same Fo−Fo data (the "Fo−Fo limit").
- **Extrapolated-map CC,** against the dark-map baseline.
- **Descriptors:** R_iso and the nonlinearity σ₆/σ₅.

Data are computed as F(t) = Σ pᵢ Fᵢ, which equals the ensemble Fcalc; no ensembles or MTZ files are written.

```
../.venv/bin/python sweep.py delays activation resolution                       # perfect data
../.venv/bin/python plot_sweeps.py; ../.venv/bin/python plot_noisy_sweeps.py
```

Results are in `sweeps/`: `scorecard.csv`, `scorecard.png` (perfect data), `scorecard_noisy.png` and `scorecard_noisy_summary.csv` (10 replicates, median, quartiles and range), and one `<sweep>.json` per sweep.

## Historical parametric measurement errors (`error_model.py`)

The archived `*_noisy` sweeps used the 9S06 correction below. The code now
rejects any correction that would make a principal B value non-positive.
This rules out the historical correction at 1.0, 1.5 and 2.0 Å for the
cleaned structures. The donor simulations use the Wilson models above.

The error form is calibrated on the measured 9S06 intensities (2.05 Å):

- **Error model:** per resolution shell, σ(I)² = a + g·I + (ε·I)², the background, counting and multiplicative terms.
- **Scale:** between the measured intensities and our Fcalc.
- **Anisotropy:** relative B of +10 Å² along b* and −10 Å² along c*.

The calibration reproduces 9S06's ⟨I/σ⟩ in every shell, and the error ratio between weak and strong reflections.

**CarH crystals at resolution d use PDB medians** from `formatted_pdb_table.xlsx`:

- **Signal:** every atom's B is shifted so the model's mean B equals the PDB median at d (`pdb_resolution_vs_B.csv`, about 6.0·d^2.2).
- **Errors:** scaled so that the overall and outer-shell ⟨I/σ⟩ equal the PDB medians at d (`pdb_resolution_vs_isigi.csv`). The outer shell takes priority. At high resolution the background is also allowed to rise with resolution.

**Each simulated time series** has one dark dataset, whose noise is shared by every light-minus-dark difference, and independent noise for each delay. Noise is added to the intensities, which are converted to amplitudes with French–Wilson.

- **Validation:** `error_model.png`.
- **Resolution vs B across the PDB:** `pdb_resolution_vs_B.png`.

**Known limitations:**
- At 2.4–2.9 Å, the simulated data have about half the real fraction of negative intensities.
- The error bar (spread) from `resolve.py` is not yet reliable under noise. The search finds only one feasible solution for 6 states, so the spread is 0.
