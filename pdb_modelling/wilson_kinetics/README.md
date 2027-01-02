# Resolution and kinetic recovery in TtCarH

**The large penalty at 1.0 Å depends on the original B-factor treatment.**
At 5%, 10%, 15% and 20% occupancy, the median lifetime error from q-weighted
maps fell with each improvement in resolution from 3.0 to 1.0 Å under both
positive B models. At 30% and 50% occupancy, 1.5 Å gave slightly smaller errors
than 1.0 Å. The earlier advantage of weighting difference maps by 1/σ
at 1.0 Å disappeared.

[Explore the results](comparison.html) · [Per-replicate scores](scores.csv) ·
[Medians and quartiles](medians.csv) · [Paired differences](paired.csv) ·
[Methods and reproduction](REPRODUCE.md)

## Resolution and occupancy

We used the same ten seeds, donor schedule and 28 delays as in the archived
simulations. The primary model assigns one uniform Wilson B to all atoms at
each resolution. The sensitivity control scales the individual atomic B
values proportionally. Both use the [previously calibrated parameters](../wilson_validation/README.md).

![Pooled lifetime error of q-weighted difference maps at 30% and 10% occupancy](resolution.png)

The table gives the median pooled error in the five sorted decay lifetimes
for q-weighted difference maps, in per cent. Each column is a different
simulated diffraction limit.

| Occupancy | B model | 1.0 Å | 1.5 Å | 2.0 Å | 2.5 Å | 3.0 Å |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 10% | Original | 16.69 | 3.75 | 5.48 | 13.38 | 61.49 |
| 10% | Uniform | 0.71 | 1.86 | 5.03 | 14.90 | 33.12 |
| 10% | Proportional | 0.98 | 1.92 | 4.85 | 13.89 | 30.54 |
| 30% | Original | 1.78 | 0.65 | 1.01 | 2.99 | 4.94 |
| 30% | Uniform | 1.00 | 0.77 | 1.34 | 2.21 | 3.35 |
| 30% | Proportional | 0.88 | 0.75 | 1.21 | 1.86 | 4.26 |

At 10% occupancy the 1.0 Å error was smaller than the 1.5 Å error for
10 of 10 seed indices with uniform B and 9 of 10 with proportional scaling.
In the original simulations it was larger in all ten comparisons.
At 30% occupancy the 1.0 Å error was smaller for only 5 and 4 indices,
respectively. The interquartile ranges overlap at 30% occupancy for both
models. In the corresponding noiseless controls, the 1.0 and 1.5 Å errors
were 1.19% and 1.22% for uniform B, and 1.04% and 1.07% for proportional
scaling. These controls use the standard solver settings.

At 50% occupancy the 1.0 and 1.5 Å medians were 2.57% and 2.19% for
uniform B and 2.32% and 1.95% for proportional scaling. In the original
series they were 1.35% and 1.47%. The error at 1.0 Å increased between
20% and 50% occupancy in both new models. This comparison does not
establish the cause of that increase.

The lowest **tested** occupancy giving a median error below 10% changes at
the two highest resolutions.

| B model | 1.0 Å | 1.5 Å | 2.0 Å | 2.5 Å | 3.0 Å |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Original | 15% | 10% | 10% | 15% | 20% |
| Uniform | 5% | 5% | 10% | 15% | 20% |
| Proportional | 5% | 5% | 10% | 15% | 20% |

At 5% occupancy all ten replicates met the criterion at 1.0 Å in each
new model. At 1.5 Å, six met it with uniform B and seven with proportional
scaling. We did not sample occupancies below 5%.

## Weighting the maps

At 30% occupancy we used the same amplitude differences to calculate each
pair of maps. Here we matched the lifetimes of corresponding reaction steps,
as in the supplementary weighting table. Values are median errors in per cent.

| Limit | B model | q | 1/σ | Replicates favouring 1/σ |
| ---: | :--- | ---: | ---: | ---: |
| 1.0 Å | Original | 1.864 | 0.791 | 8/10 |
| 1.0 Å | Uniform | 1.004 | 1.090 | 1/10 |
| 1.0 Å | Proportional | 0.885 | 0.973 | 2/10 |
| 1.5 Å | Original | 0.655 | 0.650 | 5/10 |
| 1.5 Å | Uniform | 0.774 | 0.787 | 5/10 |
| 1.5 Å | Proportional | 0.752 | 0.750 | 8/10 |

The original weighting experiment has its own paired q control. Its
1.0 Å median differs slightly from the main series. In both new models,
using 1/σ raised the median error by about 0.09 percentage points at
1.0 Å and changed it by less than 0.02 points at 1.5 Å. These results
do not support the proposed explanation of the resolution effect in
Section 3.2.

## Implications for the manuscript

- **Figure 3 and Section 3.2.** At 30% occupancy, unweighted maps usually
  outperformed unweighted reciprocal-space inputs. There are exceptions.
  At 2.5 Å with uniform B, the median step error was 2.84% for unweighted
  maps and 2.12% for ΔF. Error weighting did not always help. At 1.0 Å,
  weighting ΔF increased the median error from 1.40% to 1.72% with uniform
  B and from 1.34% to 1.74% with proportional scaling.
- **Reciprocal-space ΔF/σ.** This is a different test from weighting maps
  before Fourier synthesis. At 1.0 Å and 10% occupancy, the original
  median errors were 16.69% for q maps and 1.68% for ΔF/σ. The new
  values were 0.71% and 0.71% with uniform B, and 0.98% and 1.00% with
  proportional scaling. At 30% occupancy, q maps gave smaller median
  step errors than ΔF/σ at three of five limits with uniform B and all
  five with proportional scaling.
- **Figure 4a and Section 3.3.** Update the occupancy thresholds and
  distinguish recovery of the decay lifetimes from assignment of
  individual steps. These thresholds apply at fixed precision per delay.
- **Recovery of reaction steps in the supplement.** All ten replicates
  recovered the five simulated transitions in 28 of 30 input–resolution
  combinations for each model, up from 27 of 30. Only unweighted ΔI at
  2.5 and 3.0 Å fell short, with 8/10 at each limit for uniform B and
  7/10 for proportional scaling. Recovery of the transition set does
  not guarantee accurate rate constants.

At fixed resolution the random draws are paired by seed. Across resolutions,
the donor crystals, reflection sets and calibrated B values also change.
The comparisons therefore describe the simulated crystals. They cannot
predict what would happen if one truncated a single high-resolution dataset.
Only three donors contributed to each limit. The 1.5 Å calibration and
the sensitivity to the fit interval at 2.5 and 3.0 Å remain relevant
[limitations](../wilson_validation/README.md).

The full CKD fits cover all six inputs at 30% occupancy. At the other
occupancies we fitted the decay lifetimes for q maps and ΔF/σ. This
comparison leaves the delay sweep, larger uncertainty multipliers, the
separate Figure S1 controls and the three-day beamtime simulations untested
under the new models. The manuscript and its figures remain unchanged.
