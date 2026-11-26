# Full output of the TtCarH runs for the SI per-input figures

Reruns the `ra_inputs_check` design (TtCarH, 30 % occupancy, 28 delays, PDB-median crystal at 1.0–3.0 Å with donor errors; error-free reference plus 10 noisy replicates per resolution; six inputs) with `paper/scripts/si_runs.py`. Same seeds, so the same simulated data and fits as `ra_inputs_check`.

The difference is what is kept. `ra_inputs_check` stores summary scores only; these runs also store the recovered **rate matrix K** and **populations P** (states ordered dark*, I1–I5), so the SI figures can show the populations against delay and the lifetime of each step without sorting (which reveals lifetimes placed on the wrong steps).

```
cd ra_si_runs
sbatch --array=0 submit.sh     # test: one 1.0 A task (error-free reference, six inputs)
sbatch submit.sh               # all 55 tasks (finished inputs are skipped)
python ../paper/scripts/si_runs.py results --list   # array index -> (resolution, seed)
```

Results: `results/<input>_<d>_<seed>.npz` (330 files, a few kB each). Inputs: `fofo`, `qfofo`, `dF`, `dF_sigma`, `dI`, `dI_sigma`; seed −1 is the error-free reference.

Figures (locally, after copying `results/` back to `paper/si_runs/`):
```
python3 paper/scripts/si_input_fig.py paper/si_runs <input> <d>
```
