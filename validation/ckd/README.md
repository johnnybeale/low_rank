# Checking the CKD signal constraint

The optional `signal_budget=0.5` tests how far a recovered state falls below its physical floor. It uses the larger of the pooled and row-specific residual scales. For each state the solver propagates these scales through the fitted population matrix, squares the standardised deficits and takes their mean over the selected rows. Each state must pass separately. An error symmetric about the floor with unit variance gives a mean of one half in expectation. This benchmark has no assigned confidence level.

The same rows determine the minimum reference scale and test the signal. A zero reference cannot compensate a negative signal. A fit with as many delays as basis functions needs an external noise estimate. The method leaves the kinetic penalties, preference for fewer transitions and scale penalty in place. A least-infeasible fallback is labelled `feasible=False`.

## What changed

| Comparison | Original | Alternative |
| --- | ---: | ---: |
| Error-free ΔF and ΔI fits with pooled lifetime error below 10% | 6/10 | 10/10 |
| Noisy CarH fits with pooled lifetime error at most 10% | 239/300 | 239/300 |
| Noisy fits admitting multiple chain orderings | 12/300 | 206/300 |
| Noisy fits with at least one accepted continuous solution | 299/300 | 300/300 |
| Noisy fits with a missing step or lifetime error at least 1,000% | 11/300 | 14/300 |
| Sampled reverse rate range in the TA example (ps⁻¹) | 0–1.003 | 0–1.019 |

[Noisy CarH](results/carh.csv) uses ten replicates at each of five resolutions and six inputs per replicate. The six inputs share observations. The 30 median capped lifetime errors were identical in the two runs. Only unweighted ΔI changed the point estimates of the errors. The population error rose in nine cases and fell in four. Six capped lifetime errors rose, and seven other changed fits were at the cap for both methods.

The solver screened all 120 chain orderings and ran the continuous sparse optimisation from every feasible chain, or the least-infeasible chain if necessary. The original and alternative criteria accepted 311 and 703 continuous solutions, respectively. The original run used one fallback for ΔI at 1 Å, seed 4. An extra check with 60 random starts on the 3 Å unweighted difference map at seed 0 returned the same two chain candidates and two accepted sparse solutions as the standard alternative fit. No random start added a feasible solution in that check.

[Error-free CarH](results/errorfree.csv) uses the same full solver for the two reciprocal-space inputs without an added 5% RMS floor. Both CSV files report population error at the 28 measurement delays. Figure S1 uses a denser 200-delay grid for its population panel.

[Transient absorption](results/ta.json) uses the reversible example in Section 3.1 with the excitation fraction fixed at one. Both searches used 60 additional random starts, each with sparse and edge-seeking objectives. Both preferred A → B → C. Direct checks admit both zero and the true reverse rate of 1 ps⁻¹. The ranges describe the solutions found in these searches.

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
- `candidates` counts feasible discrete chains and `continuous` counts accepted sparse refinements. `aggregate_max_loss` independently checks all returned solutions using the pseudoinverse of the population matrix. The largest value was 0.500000009, within numerical precision of the propagated bound for poorly conditioned matrices.

The paired tables used Python 3.13, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.0 and Gemmi 0.7.5. The runs reused cached state factors. To save memory at 1 Å, seeds 4–9 evaluated the French–Wilson quadrature in blocks after shell calibration. This gave identical arrays in a direct six-input check at 3 Å. The driver above computes the same expressions without this memory optimisation.

We also ran the tests, TA and the 3 Å ΔI example at seed 7 with NumPy 2.5.4 and SciPy 1.18.1. In that example, two chains exchanged the final two rates. Their reference scales agreed to numerical precision, each had five transitions and their sparsity scores differed by less than one part in a billion. Changing the numerical libraries reversed their ranking. The alternative lifetime error was 216% in the paired table and 49% in the repeat. The TA conclusion was unchanged. This sensitivity and the increased number of admissible orderings are reasons to retain the original default.
