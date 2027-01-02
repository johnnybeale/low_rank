# TtCarH diffraction validation before kinetic analysis

Both models give strictly positive atomic B factors at all five resolutions.
The calculated structure factors pass independent numerical checks for the
dark state and I1–I5. Two empirical uncertainties remain relevant to the
kinetic comparison. The 1.5 Å result depends on the reference band used to
assess intensity fall-off, and the fitted B is sensitive to the fitting
interval at 2.5 and 3.0 Å. No kinetics were fitted in this validation.

## Model and calibration

[Holton & Frankel (2010), equation 9](https://doi.org/10.1107/S0907444910007262)
approximate mean squared structure factors using a common Wilson B. Here we
apply that approximation to the atomic contribution of each cleaned TtCarH
structure. The uniform model sets every atomic B to the same fitted value.
The sensitivity control multiplies the original B of every atom by a single
positive factor. Both parameters are fitted to the dark structure alone and
applied unchanged to all intermediates. Coordinates and occupancies are
preserved. Each state's flat solvent contribution is calculated separately
with the original mask, scale 0.35 and solvent B of 46 Å². No further
resolution-dependent correction is applied to the combined amplitudes.

For each limit we use the three experimental datasets already selected for
error transfer, listed in [parameters.csv](parameters.csv). We withhold the
outer band and divide the remaining range to 3.5 Å into 40 bins of equal
width in 1/d². Within each bin we take the mean of I/ε, including negative
measurements with finite positive uncertainties. The fitted statistic is
−2 times the slope of the logarithm of these means against 1/d², with a free
intercept. We vary the atomic B or multiplier until the calculated statistic
matches the median of the three experimental values. This relative fit
includes the scattering of the actual model and its solvent. The resulting
B values are effective simulation parameters, not estimates of individual
atomic displacements in the experimental crystals.

## Predictions for the withheld reflections

The last three columns give the ratio of mean dark intensity in the withheld
band to that in the comparison band. All five datasets at each resolution
use the same measured range. Endpoints below are rounded.

| Limit (Å) | Uniform B (Å²) | Control multiplier | Withheld (Å) | Comparison (Å) | Donor range | Uniform | Control |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 | 7.95 | 0.1602 | 1.000–1.05 | 1.50–1.55 | 0.0634–0.1092 | 0.0842 | 0.0909 |
| 1.5 | 14.62 | 0.2897 | 1.505–1.55 | 2.00–2.10 | 0.1137–0.1195 | 0.1343 | 0.1433 |
| 2.0 | 17.92 | 0.3491 | 2.000–2.10 | 2.50–2.75 | 0.2133–0.3886 | 0.3253 | 0.3241 |
| 2.5 | 52.29 | 1.1598 | 2.500–2.60 | 3.00–3.10 | 0.2268–0.3755 | 0.2297 | 0.2349 |
| 3.0 | 61.07 | 1.4013 | 3.010–3.10 | 3.40–3.50 | 0.3311–0.4779 | 0.3651 | 0.3489 |

At **1.5 Å**, the two ratios exceed the largest observed value by 12% and
20%. To locate the discrepancy we normalised each band separately by the
geometric mean of the 40 fitted shell means, correcting for ε throughout.
The uniform model gives 0.152 in the outer band (donors 0.144–0.153) and
1.130 in the comparison band (donors 1.256–1.313). The unusually weak
comparison band therefore accounts for most of the excess. The control gives
0.159 and 1.112. With this broader normalisation both models also fall about
3% below the lowest donor in the 2.5 Å outer band. The three-donor ranges are
descriptive. The [profiles](profiles.csv) were checked without retuning.

At **2.5 and 3.0 Å**, extending the fitting interval to 4.0 Å changes the
uniform B from 52.29 to 43.76 Å² and from 61.07 to 52.09 Å², respectively.
Including the withheld reflections instead gives 51.15 and 54.71 Å².
The primary 3.0 Å fit spans only 3.1–3.5 Å. The [fit comparisons](fits.csv)
also include a 20-bin fit and intensity ratios at nominal cut-offs. The
proportional control tests the treatment of atomic variation. It does not
resolve uncertainty in the fitting interval.

## Numerical and error checks

- [State checks](states.csv) cover 41,460 atomic sites across six states per
  model and resolution. The lowest atomic B was 4.972 Å². For each of the 60
  combinations we subtracted the independently calculated solvent term and
  compared the atomic FFT with direct summation on 32 seeded reflections in
  the highest-resolution 5%. The largest relative L2 error was 0.0334%
  (tolerance 0.2%). All fitted slope residuals were below 0.00002 Å²
  (tolerance 0.01 Å²).
- [Error transfer](donors.csv) used ten paired random seeds per donor and
  model, giving 300 simulated dark measurements. For each model, 13 of 15
  donors agreed within 3% in overall mean I/σ. The largest deviations for
  uniform and proportional scaling were 12.1% and 12.2% overall (3E8Z),
  22.8% and 24.0% in the outer 5% by reflection count (4Q7F), and 3.60 and
  3.67 percentage points in the fraction of negative intensities (3E8Z).
  This checks transfer of measured uncertainties. The same donor crystals
  supplied the calibration data, so it does not test generalisation to
  independent crystals.

## Reproduction

From the repository root with the dependencies in `requirements.txt`, run

```sh
python -m pdb_modelling.validate_wilson --refit
python -m pytest pdb_modelling/test_wilson.py pdb_modelling/test_validate_donor_errors.py
```

Omit `--refit` to check the stored calibration. The validation only writes
CSV files here. The archived kinetic results and figures correspond to the
earlier model in revision `07375cb`.

For donor measurements, `sweep.simulate_data` defaults to `b_model="uniform"`.
Use `b_model="proportional"` for the control. With `noise=False`, an explicit
model gives a matched noiseless reference and omission retains the native
structures. The input and grid drivers specify the model for both noisy
and noiseless runs. They read `CARH_B_MODEL` and put each model in its own
subdirectory under `INPUTS_OUT` or `GRID_OUT`. Use fresh output roots after
any recalibration. The archived plotting and aggregation scripts still
read the old result paths.
