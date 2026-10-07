# CarH resolution grids on ra

This folder is self-contained. It runs the TtCarH time-resolved simulation with realistic measurement errors over two grids, with 10 replicates per point, to show how data resolution changes the number of delays and the activation fraction needed:

| Grid | Resolutions (Å) | Second parameter | Points | Runs |
| --- | --- | --- | --- | --- |
| `res_x_delays` | 1.5, 1.8, 2.0, 2.3, 2.6, 3.0 | 6, 7, 8, 9, 10, 12, 15, 20, 28, 40 delays (30 % activation) | 60 | 600 |
| `res_x_activation` | 1.5, 1.8, 2.0, 2.3, 2.6, 3.0 | 5, 10, 20, 30, 50, 70, 100 % activation (28 delays) | 42 | 420 |

That's 1,020 runs in total. On 2 cores a run takes 3–7 minutes (the worst case, 1.5 Å with 40 delays, is about 6.5 minutes) and peaks at about 2.3 GB of memory. The total is roughly 120 CPU-hours: 102 array jobs, each of about 1–1.5 hours.

Python only: no Phenix or CCP4 needed. It runs in the shared Cristallina processing environment `crmx-proc` (numpy, scipy, scikit-learn, gemmi, matplotlib), which `submit_ra.sh` activates.

## What each run does

The setup is the same as the sweeps in `low-rank_tests/pdb_modelling` (see `sweep.py`, `run_point`):

- **Truth.** Six TtCarH states (cleaned models in `pdb_modelling/states_clean/`): dark, then I1–I5 from 9S08, 9S09, 9S0A, 9S0B and 9S0J.
- **Kinetics.** Every molecule starts dark. The activated fraction follows dark → I1 → … → I5, with lifetimes of 1 ns, 55 ns, 5.5 µs, 550 µs and 5.5 ms. Delays are log-spaced from 100 ps to 100 ms.
- **A crystal at resolution d** is a PDB-median crystal (`pdb_modelling/error_model.py`):
  - every atom's B is shifted so the mean B equals the PDB median at d;
  - σ(I) has the form calibrated on the 9S06 dark intensities, scaled to the PDB-median overall and outer-shell ⟨I/σ⟩ at d.
- **Measurement.** The dark dataset is measured once, and its noise is shared by every light-minus-dark difference. Each delay is measured independently. Amplitudes come from French–Wilson.
- **Analysis.** Fo−Fo maps use dark phases in a 6 Å cofactor mask. The constrained kinetic resolution (`resolve.py`) then resolves them into 6 states.
- **Scoring:**
  - worst lifetime error and worst population error;
  - difference-map CC with the true Δρ, and the best CC possible from the same data (`oracle_cc`);
  - extrapolated-map CC against the dark map alone;
  - Fo−Fo S/N, R_iso, and the rank estimate.

## Running it

### 1. Copy the folder to ra

```
rsync -av ra_resolution_grid/ <user>@ra.psi.ch:<some dir>/ra_resolution_grid/
```

Or `git pull` the `low-rank_tests` repository on ra and work in `ra_resolution_grid/`.

### 2. Activate the Python environment

```
cd ra_resolution_grid
source /sf/daq/source-conda
conda activate /sf/cristallina/config/python/.pixi/envs/crmx-proc
python check_env.py          # versions + required gemmi functions; ends "environment OK"
```

`crmx-proc` is defined in the Cristallina pixi autodeploy repository (`autodeploy_config/sf_cristallina_python`, `[feature.crmx_proc.dependencies]`, which includes `scikit-learn==1.9.1`). The SLURM script activates it the same way. No private environment is created.

### 3. Quick check

These run on the login node and take a few minutes; remove the test result afterwards.

```
python run_grid.py --list | head        # 1020 tasks, 102 array jobs
python run_grid.py --task 520           # 3.0 Å, 8 delays, replicate 0 (~5 min)
rm results/res_x_delays/task_00520.json
```

### 4. Submit

```
sinfo -s                       # check the partition name / time limit; edit submit_ra.sh if needed
sbatch submit_ra.sh            # array 0-101, at most 50 at once, 2 CPUs and 8 GB each, 4 h limit
squeue -u $USER
```

Array element *j* runs tasks `10j … 10j+9`, the 10 replicates of one grid point. Logs go to `logs/`.

### 5. Resume after failures or timeouts

Each task writes `results/<grid>/task_NNNNN.json` atomically, and finished tasks are skipped. To redo whatever is missing, run `sbatch submit_ra.sh` again (or `sbatch --array=<list> submit_ra.sh` for specific elements). `python run_grid.py --list` shows how many tasks are done (with `crmx-proc` active).

A task that raises an error writes a result with `"status": "failed"` and the error message. It is not retried automatically: delete that json and resubmit.

### 6. Collect

```
python aggregate.py          # with crmx-proc active
```

This writes to `summary/`:

| File | Contents |
| --- | --- |
| `all_runs.csv` | one row per run, every metric |
| `grid_summary.csv` | per grid point: the number of replicates, the median and quartiles of each metric, and `frac_reliable` (the fraction of replicates with every lifetime within 10 %) |
| `res_x_delays.png`, `res_x_activation.png` | heat maps: fraction reliable, median worst lifetime error, median difference-map CC and median extrapolated-map CC |
| `design_map.png` | from `python plot_design.py`: the design summary (fraction reliable with the ≥ 80 % cells outlined, fewest delays and activation window per resolution) |

Copy `results/` and `summary/` back. They're small, a few MB.

## Files

| File | Purpose |
| --- | --- |
| `run_grid.py` | task table (fixed order) and runner |
| `submit_ra.sh` | SLURM array script |
| `aggregate.py` | summary tables and heat maps |
| `check_env.py` | checks the active environment (packages, gemmi functions) |
| `requirements.txt` | packages and versions the code was tested with (for reference; on ra use `crmx-proc`) |
| `lowrank.py`, `resolve.py` | kinetic models, global fit, constrained kinetic resolution |
| `pdb_modelling/sweep.py` | `run_point`: one simulated experiment and its scorecard |
| `pdb_modelling/error_model.py`, `error_model.json` | error model and its 9S06 calibration |
| `pdb_modelling/pdb_resolution_vs_B.csv`, `pdb_resolution_vs_isigi.csv` | PDB medians of mean B and ⟨I/σ⟩ (overall, outer shell) vs resolution |
| `pdb_modelling/simulate.py`, `analyse.py`, `populations.py` | structure factors, maps and masks, kinetic model |
| `pdb_modelling/states/`, `states_clean/` | TtCarH state models (deposited-derived and cleaned) |
| `pdb_modelling/sf_data/9S06-sf.cif` | 9S06 intensities, only needed to recalibrate the error model |

## Known limitations

- The error bar (`spread`) from `resolve.py` is not reliable under noise with 6 states: the search finds only one feasible solution. It is recorded but should be ignored.
- At 2.4–2.9 Å the simulated data have about half the real fraction of negative intensities.
- Results are from synthetic data built from refined models. The PDB-median statistics come from entries up to March 2017, mostly cryo and synchrotron data.
