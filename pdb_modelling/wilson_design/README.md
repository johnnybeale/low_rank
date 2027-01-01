# Sampling, noise and kinetic recovery in TtCarH

**The recommendation to start with two to three delays per decade holds.**
With the same three-day budget, 30 delays gave smaller median lifetime
errors than 10 at all four resolutions at both 20% and 30% occupancy.
The choice between 20 and 30 delays depended on the resolution and
occupancy. These three schedules alone cannot locate a continuous optimum.

[Interactive comparison](comparison.html) · [Methods and reproduction](REPRODUCE.md) ·
[Archived fits](replicates.zip)

## Three days of beamtime

![Original and uniform Wilson B median step lifetime errors at three sampling densities](beamtime.png)

At 20% and 30% occupancy, 30 delays improved on 10 for 62 of the 80
comparisons paired by seed. At 5% and 10% occupancy the effect was less
consistent. Across all occupancies, 30 delays gave a smaller median error
than 10 in 13 of 16 comparisons, a larger error in two and a tie at the
scoring ceiling in one. The median ratio of peak light–dark Rᵢₛₒ to the
matched noise baseline fell with each increase in the number of delays
in all 16 cases.

The table shows which schedule gave the smallest median pooled error
in matched step lifetimes.

| Resolution | Original, 20% occupancy | Uniform B, 20% | Original, 30% occupancy | Uniform B, 30% |
| ---: | ---: | ---: | ---: | ---: |
| 1.5 Å | 30 | 20 | 30 | 20 |
| 2.0 Å | 30 | 30 | 30 | 30 |
| 2.5 Å | 20 | 20 | 20 | 30 |
| 3.0 Å | 30 | 30 | 30 | 30 |

At 1.5 Å the advantage of 20 delays over 30 was small. The respective
errors were 1.75% and 2.35% at 20% occupancy, and 1.05% and 1.51% at
30% occupancy. At 2.5 Å and 30% occupancy, 30 delays gave 5.78% error
compared with 7.40% for 20 delays.

We recomputed the medians after omitting each donor crystal in turn.
The preferred uniform-B schedule was unchanged in seven of these eight
conditions for every omission. At 3.0 Å and 20% occupancy, removing 5HIE
made 10 delays preferable to 30. Neither schedule achieved a median error
of 10% there. Only three donors contributed at each resolution, and the
same donors recur across conditions.

[Paired scores](beam_scores.csv) · [Medians and quartiles](beam_medians.csv) ·
[Schedule comparisons and donor omissions](sampling.csv)

## Occupancy and accuracy

The number of three-day conditions meeting the 10% median error criterion
increases from 11 to 15 out of 48. All eleven original successes remain.

| Resolution | Lowest tested occupancy meeting 10% with any schedule, original | Uniform B | Qualifying delays at this occupancy with uniform B |
| ---: | ---: | ---: | :--- |
| 1.5 Å | 20% | 10% | 20 and 30 |
| 2.0 Å | 20% | 20% | 20 and 30 |
| 2.5 Å | 30% | 30% | 20 and 30 |
| 3.0 Å | None | None | None |

- **5% occupancy.** No schedule met the criterion. The claim that every
  median exceeded 80% no longer holds. The best median was 30.1% at
  1.5 Å with 30 delays, down from an overall minimum of 81.9%.
- **1.5 Å.** At 10% occupancy, the errors for 10, 20 and 30 delays were
  13.80%, 7.54% and 5.45%. Eight of ten replicates met the criterion with
  20 delays, and nine with 30. At 20% occupancy all three schedules still
  met the criterion.
- **2.0 Å.** With 30 delays, halving occupancy from 20% to 10% raised the
  median error from 4.80% to 29.20%. The corresponding original values
  were 8.52% and 52.56%. At 10% occupancy the median fraction assigned to
  the wrong state was 4.06%, down from 7.24%. The distinction between
  lifetime recovery and population recovery remains important.
- **3.0 Å.** The best median error fell from 17.1% to 11.6%, again with
  30% occupancy and 30 delays. Four of ten individual fits met the criterion.

Across 480 runs, the number missing a positive rate for at least one
simulated step fell from 55 to 39. A further seven uniform-B runs had
all five rates positive but reached the 10,000% scoring ceiling. The
heatmap marks missing steps and large errors separately.

## Fixed precision per delay

At 30% occupancy, the median sorted lifetime error for q-weighted maps
with **six delays** remained 176.8% at every resolution. In increasing
order of resolution limit from 1.0 to 3.0 Å, 7, 9, 8, 8 and 9 of the ten
fits returned the deterministic starting lifetimes. With six samples,
five exponential components and a constant can interpolate the data.
This error reflects the starting values selected by the optimiser.

| Limit | 6 delays | 8 | 10 | 14 | 20 | 28 | 40 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 Å | 176.8 | 2.47 | 1.31 | 1.26 | 1.28 | 1.00 | 0.96 |
| 1.5 Å | 176.8 | 1.82 | 2.17 | 1.11 | 0.84 | 0.77 | 0.86 |
| 2.0 Å | 176.8 | 4.59 | 5.60 | 1.41 | 1.93 | 1.34 | 1.13 |
| 2.5 Å | 176.8 | 6.80 | 12.07 | 4.77 | 2.97 | 2.21 | 1.34 |
| 3.0 Å | 176.8 | 25.27 | 18.12 | 6.10 | 4.72 | 3.35 | 2.04 |

The entries are median pooled errors in per cent. From 14 delays onwards
the median was below 10% at all five resolutions. Individual increases
in the number of delays did not always reduce error. These simulations
use more diffraction patterns in total as delays are added, and score
sorted decay lifetimes independently of assigning them to reaction steps.
The three-day results above use a fixed total budget and matched steps.

## Increased measurement uncertainty

**The high-resolution comparison in Section 3.2 reverses.** In the original
simulations at 1.0 Å, reciprocal-space ΔF/σ gave smaller median errors than
q-weighted maps at all five increased noise levels. With uniform B the
q-weighted maps gave smaller errors at every level. At eightfold uncertainty,
all ten q-map fits had errors below 10%, compared with four of ten for ΔF/σ.
The original medians at that noise level were 25.89% and 21.80%, respectively.

At 1.5–2.5 Å the q maps gave smaller median errors in 7 of 15 comparisons,
down from 14 of 15. At 2.5 Å, ΔF/σ was preferable at every increased noise
level. These simulations support retaining both inputs. ΔF/σ here is a
reciprocal-space input, distinct from applying 1/σ weights before map synthesis.

The table gives uniform-B median sorted lifetime errors in per cent at 30%
occupancy and 28 delays. Each multiplier applies to the intensity
uncertainties in both the light and dark measurements.

| Limit | Input | 2× | 3× | 4× | 6× | 8× |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1.0 Å | q maps | 0.89 | 1.00 | 1.66 | 3.31 | 4.87 |
| | ΔF/σ | 1.77 | 1.83 | 2.26 | 5.65 | 10.34 |
| 1.5 Å | q maps | 1.10 | 1.53 | 2.95 | 5.69 | 12.14 |
| | ΔF/σ | 0.79 | 1.89 | 4.25 | 9.37 | 18.02 |
| 2.0 Å | q maps | 2.02 | 3.79 | 6.59 | 12.05 | 27.61 |
| | ΔF/σ | 2.59 | 3.65 | 6.37 | 15.66 | 29.16 |
| 2.5 Å | q maps | 5.09 | 9.81 | 17.94 | 64.14 | 85.99 |
| | ΔF/σ | 3.40 | 6.55 | 14.07 | 33.10 | 63.23 |
| 3.0 Å | q maps | 11.26 | 20.43 | 32.16 | 84.23 | 152.51 |
| | ΔF/σ | 8.88 | 39.78 | 86.48 | 137.94 | >1,000 |

At 3.0 Å and eightfold uncertainty, six of ten ΔF/σ errors exceeded the
1,000% scoring cap. The table marks this explicitly. The raw fitted times
remain in the archive.

[Delay and uncertainty scores](grid_scores.csv) · [Medians and quartiles](grid_medians.csv)

## Illustrated fits in Figure 4

The examples retain the specific seed used in the original plots. They
are individual CKD fits. In panel c the pooled step error changes from
11.7% to 20.6%, and the population error from 1.65% to 2.42%. In panel d
they change from 173% to 560% and from 16.3% to 30.4%, respectively.
**Both directions of bias in panel d reverse.** The fitted lifetime of
I3 is now about one thirteenth of its true value, and the peak population
of I4 is about 25% too high. The caption, example curves and Section 3.4
need to change together.

[Example scores](examples.csv) · [Panel c fit](example_4c.npz) · [Panel d fit](example_4d.npz)

## Counting errors

At 2.5 Å the three-day counting law predicts median Rᵢₛₒ values of
12.88% for the half-set comparison and 11.89% for the 10 ns light–dark
comparison. The experimental values recorded with the original simulation
were 15.1% and 12.8%. Both fell within the simulated interquartile ranges,
as did the corresponding measurements after truncation to 3.0 and 4.0 Å.
This supports retaining the original scale as an approximation. The
historical calibration seeds were not recorded. We used the ten beamtime
seeds for this separate check.

The ranges across resolutions of the median noise-only Rᵢₛₒ against
the pooled dark in the appendix change as follows.

| Delays | Original | Uniform B |
| ---: | ---: | ---: |
| 10 | 5.7–6.8% | 4.4–6.6% |
| 20 | 7.3–8.8% | 5.8–8.5% |
| 30 | 8.5–10.4% | 6.8–10.0% |

[Calibration comparison](calibration.csv) · [Individual checks](calibration_seeds.csv)
