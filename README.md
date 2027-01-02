# Low-rank methods for time-resolved data: tests

Numerical tests of the low-rank methods proposed in the draft "Low-rank methods for
time-resolved experiments" (SVD with an asserted rate model, and NMF), on synthetic
data with known ground truth, plus a constrained kinetic method that resolves the
cases where those methods fail, and a toy time-resolved crystallography (Fo−Fo) test.

## Setup

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

For the alternative CKD signal constraint, pass `signal_budget=0.05` to
`resolve.resolve`. We tuned this value manually on the CarH simulations.
Omitting this argument retains the original analysis.
See the [paired CarH and TA comparisons](validation/ckd/README.md) for the
assumptions, results and reproduction commands.

## Files

| File | Purpose |
| --- | --- |
| `lowrank.py` | Kinetic models, the draft's SVD recipe as written, global/target fits (variable projection), NMF, scoring |
| `datasets.py` | Synthetic spectroscopic datasets (absolute or difference) with known A, P, K |
| `claims.py` | Numerical checks of each mathematical claim in the draft |
| `baseline.py` | All methods on the three baseline datasets |
| `stress.py` | Sweeps: noise, spectral overlap, rate separation, time window, reversible and dispersive kinetics, difference data, overlap × rate grid |
| `resolve.py` | Constrained kinetic resolution: feasible set of first-order models under non-negativity and valid-rate constraints; point estimate, feasible band, rate ranges, lack-of-fit |
| `bench_resolve.py`, `resolve_examples.py` | Benchmark and example figures for `resolve.py` |
| `crystal.py`, `crystal_plot.py` | Toy TR crystallography: structure factors, Fo−Fo amplitudes and difference maps, analysis |
| `crystal_timepoints.py` | How many delays are needed: sweep of the number and spacing of delays |
| `pdb_modelling/` | TtCarH real-model simulation: ensembles, error-free MTZ to 1.5 Å, Xtrapol8 light-minus-dark maps, analysis (see its README) |
| `final_results/` | Write-up of the results so far (`RESULTS.md`) and the figures it cites |
| `test_lowrank.py` | pytest suite; tests marked `draft` document failures of the draft's recipe |
| `results/`, `figures/` | Outputs of the scripts above |

Each script runs as `.venv/bin/python <script>.py` from this folder.
