# Reproducing the paired resolution comparison

The experiment uses the Wilson calibrations from [the scattering checks](../wilson_validation/README.md).
The earlier results come from the original [SI runs](../../ra_si_runs/results),
[quality grid](../../ra_quality_grid/results) and
[map weighting test](../../paper/planning/anomaly_1A/results.csv) in revision
`07375cb`. The new fits use the same input coordinates, delays, occupancies, initial
populations, number of states, restraint settings and donor schedule. Only the
B model changes between the new simulations at a given limit. No original
simulations were regenerated with a negative effective B.

## Analysis

At each resolution limit the 30% series uses the six inputs in Figure 3.
Each set of inputs shares one set of simulated observations. The inverse-σ
map test at 1.0 and 1.5 Å uses the same data. We fitted the five decays
from 12 starting points and used CKD with the original 8,000-row limit
and no random search of the feasible set. We retained the recovered rate
matrix, matched initial populations, time courses and fitted decay lifetimes.
Both B treatments also have a matched noiseless reference (seed −1).
The archived reference used native atomic B values. These references are
excluded from all ten-seed summaries. They use the standard fitting
tolerances and the 28 measured delays. Figure S1 uses a separate uncertainty
sweep and a denser grid for scoring populations.

For the other occupancies the comparison concerns sorted decay lifetimes
in Figure 4a and the two inputs in the supplementary robustness table.
The calculation stops after the same global fit that supplies the decay
rates to CKD. It does not assign rates to individual steps. The original
data were scored from the five archived relative lifetime errors per fit.
In all cases the time window is 0.1 ns to 100 ms, with 28 delays and the
original measurement precision per delay. We did not rerun the three-day
beamtime, variable-delay or increased-noise series.

Seed indices 0–9 select donor 0, 1 or 2 in a repeating cycle. This gives
four replicates from the first donor and three each from the others.
Measurement noise uses seed 1000 plus the index. The fit uses the index
itself. At fixed resolution the models share the Gaussian draws and
random offsets for matching intensity ranks. Changing the B treatment
changes intensities, ranks and transferred uncertainties. At different
resolutions the donor crystals and reflection sets also change. Differences
across resolution describe these simulated crystals, without isolating
the effect of adding high-resolution reflections to one crystal.

The pooled lifetime score is 100 × (exp(RMS(log(fitted / true))) − 1).
For matched steps, the fitted lifetimes are the reciprocals of the five
forward elements of the reordered rate matrix. For sorted decays, both
sets of decay times are ordered from shortest to longest. The scoring
follows the 1,000% cap in the original analysis. A missing forward step
counts as a failed assignment and preserves the population score of the
fit. Population error is the mean total variation distance from the true
populations at the 28 delays, in per cent. The transition-count check in
the SI uses a separate cutoff of 5% of the slowest fitted decay rate.
A recovered transition set alone does not guarantee correct assignment
of the rates.

The historical weighting test has its own q-weighted baseline. Its median
at 1.0 Å was 1.86%, compared with 1.78% in the main archived series.
The weighting comparisons use the paired control from the same calculation.
The reciprocal-space ΔF/σ input is distinct from 1/σ weighting before
Fourier synthesis. Quartiles use linear interpolation. Paired changes
are medians of within-seed differences in percentage points, which may
differ from the difference between two medians.

At 30% occupancy the original SI and quality-grid archives agree to within
5 × 10⁻¹⁴ percentage points for all 100 sorted lifetime scores common to the
two series. As an independent check at 1.0 Å and 10% occupancy, we repeated
seed 0 with the full CKD solver and the NumPy French–Wilson calculation.
For both models and both inputs the sorted lifetime error agreed with the
occupancy calculation to within 0.000001 percentage points.

## Data products

The two reruns produced 700 full fits (600 noisy, 60 noiseless and 40
inverse-σ map controls) and 1,000 additional decay fits. Together with
850 archived results these give 2,550 rows. All fits returned results.
The optimiser produced numerical warnings on some trial steps. We checked
the stored lifetimes, populations and rate matrices for finite values
where applicable. Missing transitions and capped errors are retained.

- [Interactive comparison](comparison.html) shows the ten noisy seeds, median and interquartile range.
- [Scores](scores.csv) contains the per-replicate results for the archived and new models. Blank fields denote metrics that were not evaluated.
- [Medians](medians.csv) contains grouped quartiles and counts at or below 10%. The paper applies the 10% criterion to the median lifetime error.
- [Paired contrasts](paired.csv) reports the first condition minus the second. Lower means a smaller error in the first condition. A comparison across limits pairs index labels only.
- [Replicates](replicates.zip) contains the individual new fits. Each SI archive contains the model, fitted parameter, donor and seed. The occupancy files retain each input's five sorted lifetimes.

## Repeat the scoring

From the repository root with the project dependencies installed, unpack
the archived fits into an empty runs directory tree on a fresh checkout.
The calculations in the current working tree are already unpacked.

```sh
cd pdb_modelling/wilson_kinetics
unzip -n replicates.zip
cd ../..
python -m pdb_modelling.wilson_kinetics.score
python -m pdb_modelling.wilson_kinetics.summarise
python -m pdb_modelling.wilson_kinetics.plot
```

## Regenerate the simulated observations and fits

The drivers skip completed files. Use a fresh checkout without unpacking
the archive for a new calculation. The full comparison used Python 3.13,
Gemmi 0.7.5, NumPy 2.4.6 and SciPy 1.17.1. The native grid and mask match
the manuscript scripts. The grid is sampled at three points per resolution
element, with even dimensions. Boolean mask order is preserved so that
the same constraint rows are sampled.

The portable default uses the repository's French–Wilson conversion.
For the full 1.0 and 1.5 Å series and the additional occupancy calculations
we used the optional macOS Accelerate implementation of the same 120-point
quadrature from the earlier resolution audit. The other three full series
used the NumPy implementation. The optional library can be built with

```sh
clang++ -std=c++17 -O3 -dynamiclib pdb_modelling/wilson_kinetics/fw.cpp -framework Accelerate -o /tmp/carh-fw.dylib
```

The commands below assume that library is available. Omit the
`--quadrature` arguments on other platforms. Floating-point differences
between implementations and numerical libraries can affect individual
optimiser trajectories.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export STATE_SET=states_clean DARK_START=1 F_ACT=0.3
for model in uniform proportional
do
    python -m pdb_modelling.wilson_kinetics.run "$model" 1.0 1.5 --quadrature /tmp/carh-fw.dylib
    python -m pdb_modelling.wilson_kinetics.run "$model" 2.0 2.5 3.0
    python -m pdb_modelling.wilson_kinetics.occupancy "$model" 1.0 1.5 2.0 2.5 3.0 --occupancies 5 10 15 20 50 --quadrature /tmp/carh-fw.dylib
done
```

Use the three scoring commands above after the fits finish.
