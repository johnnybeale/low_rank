# Checking the CKD signal constraint

The optional `signal_budget=0.05` tests how far a recovered state falls below its physical floor. It uses the larger of the pooled and row-specific residual scales. For each state the solver propagates these scales through the fitted population matrix, squares the standardised deficits and takes their mean over the selected rows. Each state must pass separately.

We tuned the tolerance manually on the CarH simulations. We sought to recover the lifetimes in the error-free data while limiting the number of alternative rate orderings and avoiding empty candidate sets in the noisy data. We used the same simulations for tuning and comparison. The value 0.05 has no assigned confidence level. Omitting `signal_budget` retains the original analysis used for the figures.

The same rows determine the minimum reference scale and test the signal. A zero reference cannot compensate a negative signal. A fit with as many delays as basis functions needs an external noise estimate. The method leaves the kinetic penalties, preference for fewer transitions and scale penalty in place. A least-infeasible fallback is labelled `feasible=False`.

## What changed

| Comparison | Original | Alternative |
| --- | ---: | ---: |
| Error-free ΔF and ΔI fits with pooled lifetime error below 10% | 6/10 | 10/10 |
| Noisy CarH fits with pooled lifetime error at most 10% | 239/300 | 239/300 |
| Noisy fits admitting multiple chain orderings | 12/300 | 15/300 |
| Noisy fits with at least one accepted continuous solution | 299/300 | 300/300 |
| Noisy fits with a missing step or lifetime error at least 1,000% | 11/300 | 11/300 |
| Sampled reverse rate range in the TA example (ps⁻¹) | 0–1.003 | No feasible solution |

[Noisy CarH](results/carh.csv) uses ten replicates at each of five resolutions and six inputs per replicate. The six inputs share observations. The lifetime and population errors were identical for each pair of fits.

The solver screened all 120 chain orderings and ran the continuous sparse optimisation from every feasible chain, or the least-infeasible chain if necessary. The original and alternative criteria accepted 311 and 315 continuous solutions, respectively. The original run used one fallback for ΔI at 1 Å, seed 4. The alternative admitted two orderings in that case, but the lifetime error still reached the cap.

The counts include the existing penalty on reference scales above 1.25 times the smallest admissible scale. Before this penalty, all 300 noisy fits admitted multiple orderings at the chosen tolerance.

[Error-free CarH](results/errorfree.csv) uses the same full solver for the two reciprocal-space inputs without an added 5% RMS floor. Both CSV files report population error at the 28 measurement delays. Figure S1 uses a denser 200-delay grid for its population panel.

[Transient absorption](results/ta.json) uses the reversible example in Section 3.1 with the excitation fraction fixed at one. Both searches used 60 additional random starts, each with sparse and edge-seeking objectives. The original criterion preferred A → B → C and admitted the true reverse rate of 1 ps⁻¹. At 0.05 the alternative found no feasible solution. Direct checks of both mechanisms gave a maximum mean squared deficit of approximately 0.200. The fallback supplies no preferred scheme or admissible rate interval.

## Reproduction

Run from the repository root after installing the project requirements. Supply new CSV paths. The full CarH comparison is computationally expensive. Use `--resolutions 3 --seeds 7 --inputs dI` for a single noisy example.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export DARK_START=1 F_ACT=0.30 STATE_SET=states_clean TAU_FORM=1e-9
python -m validation.ckd.ta --output /tmp/ckd-ta.json
python -m validation.ckd.carh /tmp/ckd-noisy.csv
python -m validation.ckd.carh /tmp/ckd-errorfree.csv --seeds -1 --inputs dF dI
```

- `stored_` re-scores the archived fits in `ra_si_runs/results`. The figures still use the archived analyses. Compare `legacy_` and `aggregate_` for paired reruns on identical data. Their results can differ from the archive. For instance, the median 3 Å ΔF lifetime error was 10.04% in the archive and 9.35% in both reruns.
- `exact_chain` checks which transitions are present. It does not establish that the rates were assigned correctly. A blank `lifetime_pct` means a missing positive step. The plotted metric `capped_pct` assigns these fits and larger errors 1,000%.
- `candidates` counts feasible discrete chains and `continuous` counts accepted sparse refinements. `aggregate_max_loss` independently checks all returned solutions using the pseudoinverse of the population matrix. The largest value agreed with the 0.05 limit to within 10⁻¹².

The paired tables used Python 3.13, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.0 and Gemmi 0.7.5. The alternative noisy fits reused the global fits, selected rows and residual scales from the tolerance sweep. A joint QR factorisation preserved the inner products used to match state signals. The full driver above recomputes these quantities from the simulated data. As a memory optimisation the sweep evaluated the French–Wilson quadrature in blocks after shell calibration. This gave identical arrays in a direct six-input check at 3 Å.

We repeated the TA comparison and the 3 Å ΔI fit at seed 7 with NumPy 2.5.4 and SciPy 1.18.1. The alternative again found no feasible TA solution. Both numerical environments admitted two orderings for ΔI and gave a pooled lifetime error of 49.37% for the selected solution.
