# Which input works best with realistic errors? (replicates on ra)

Runs `pdb_modelling/inputs_check.py` as a SLURM array: TtCarH, 30 % activation, 28 delays, PDB-median crystal at 1.0, 1.5, 2.0, 2.5 and 3.0 Å with the measured errors of real PDB datasets (donor error model, `pdb_modelling/error_model.py`; three donors per resolution in `pdb_modelling/sf_data/donors/`).

Per resolution there is one error-free reference (seed −1) and 10 noisy replicates (seed k uses donor k mod 3, with independent noise), so 55 tasks. Each task analyses the same data as six inputs:

| Input | Data |
| --- | --- |
| FoFo maps | (\|F_t\| − \|F_dark\|) with dark phases, cofactor mask |
| FoFo maps, q-weighted | the same, each reflection weighted by q = 1 / (1 + σ²/⟨σ²⟩ + 0.05 ⟨ΔF²⟩/⟨⟨ΔF²⟩⟩), fixed across delays |
| amplitudes dF | French–Wilson \|F_t\| − \|F_dark\| per reflection |
| dF / sigma | the same, divided by σ(ΔF) |
| intensities dI | I_t − I_dark per reflection |
| dI / sigma | the same, divided by σ(ΔI) |

```
cd ra_inputs_check
sbatch --array=0 submit.sh     # one 1.0 A task as a test
sbatch submit.sh               # all 55 (finished tasks are skipped)
INPUTS_OUT=$PWD/results python ../pdb_modelling/inputs_check.py --summary   # -> results/summary.csv
```

Results: `results/<d>_<seed>.json` (per-step lifetime errors, population error, difference-map CC per input). `python ../pdb_modelling/inputs_check.py --list` prints which array element is which task.
