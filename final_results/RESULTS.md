# Resolving intermediates in time-resolved data: results so far

*J. Beale, 5 October 2026 (updated 7 October 2026). Synthetic-data study accompanying the draft "Low-rank methods for time-resolved experiments".*

## Summary

The draft's SVD recipe, applied as written, does not recover the intermediate states: on every test dataset the recovered spectra were 95–98% wrong. We built a **constrained kinetic method** that does recover them:

- **Spectroscopy:** spectra come back to within 0.5–3% when the kinetic model is identifiable.
- **Difference data:** spectra come back to within 0.7%, where the earlier methods erred by 25–84%.
- **Ambiguous models:** when the data cannot pin down the model, the method reports an error bar that contains the truth.
- **Crystallography:** on a simulated time-resolved crystallography series, it recovers rates to within 3% and intermediate structures at map correlation 0.94–0.999 from Fo−Fo difference maps.
- **Delays needed:** 5–6 log-spaced delays are enough for a three-intermediate system, and spacing matters more than count.
- **Real models (TtCarH, 6 structures):** on an error-free simulated Fo−Fo series, all five lifetimes come back to within 16%, including the 1 ns formation from dark. The intermediate maps reach the Fo−Fo limit (extrapolated map CC 0.97–0.99, against 0.85–0.95 for the dark map).
- **Realistic errors set the experiment design (TtCarH, 1,020 simulated experiments):** reliable kinetics need about 15–20 delays at 1.5–1.8 Å. At 2.0–2.3 Å, 30% activation is not enough even with 40 delays, and 50–70% activation is needed. From 2.6 Å almost no setting tested works. 10% activation or less, or 7 delays or fewer, fail at every resolution.

All results are from synthetic data with known ground truth. None has yet been tested on a real dataset.

## 1. Method

A global fit gives X ≈ DAS·B, where B contains the fitted exponentials exp(−kᵢt) and a constant. Every first-order kinetic model with these rates produces populations P = M·B for some invertible n×n matrix M, with spectra A = DAS·M⁻¹. All of these models fit the data equally well, so the data alone cannot choose M. Four physical constraints narrow it down:

| Constraint | Form |
| --- | --- |
| Populations sum to 1 | 1ᵀM = (0, …, 0, 1) |
| Known initial state (optional) | M·1 = p₀ |
| Valid rate matrix | K = M·Λ·M⁻¹ has non-negative off-diagonal rates |
| Real absolute signals | A + α·g ≥ 0 (a floor replaces 0 for Fourier-truncated maps) |

Here g is the ground-state spectrum or dark map for difference data, and α is a scale factor (0 for absolute data).

The method (`resolve.py`) searches the set of matrices M that satisfy these constraints to within the noise. It reports:

- **Point estimate:** the solution with the smallest α, then the fewest significant rate constants. This is the most parsimonious mechanism.
- **Spread:** the largest spectral distance from the point estimate to any other solution that satisfies the constraints. It is an error bar in the same units as the error.
- **Rate ranges:** the range of every rate constant kᵢⱼ across those solutions.
- **Lack of fit (LOF):** the variance of the kinetic-fit residual divided by the residual variance after a rank-n SVD. It is about 1.00 when a first-order model fits; above 1.02 the model is inadequate.

## 2. Spectroscopic tests

The test data are synthetic transient spectra with 301 wavelengths and 120 log-spaced delays, built from Gaussian bands with known A, P and K. Noise is 1% unless stated otherwise.

![Figure 1](fig1_resolve_examples.png)

**Figure 1.** What the method returns. *Left:* on difference data (ΔX = (A − αg)P), all four difference spectra are recovered to within 0.7%, with α = 1.12 (true value 1). *Right:* the true model has a reversible step (1⇄2→3), which fits the data exactly as well as a chain does. The point estimate picks the chain, so state 2 is 22% wrong. But the reported spread is also 22%, the shaded band contains the truth, and the reported range k₂₁ = 0–1.00 /ps includes the true value of 1.0.

![Figure 2](fig2_resolve_benchmark.png)

**Figure 2.** Spectral error across 18 test cases, comparing NMF, an unconstrained kinetic target fit, and the constrained method (log scale; 2 seeds each). The flags on the right are the method's own diagnostics.

| Case | Constrained method | NMF | Target fit | Diagnostic |
| --- | --- | --- | --- | --- |
| Chain / parallel / 4-state photocycle | 0.5% / 2.9% / 0.6% | 0.8% / 53% / 15% | same as constrained | — |
| Noise 10% / 30% | 6% / 18% | 13% / 28% | same | spread 11% / 16% |
| Time window too short (3 ps for τ = 20 ps) | 15% | 43% | 15% | spread 14% |
| Reversible step, k₂₁ = 0.3 / 1 / 3 | 10% / 22% / 30% | 8% / 16% / 26% | same | spread 10% / 22% / 30%; band contains truth |
| Dispersive kinetics, σ = 1 / 2 | 5% / 13% | 1% / 4% | 5% / 13% | LOF 2.3 / 4.0 |
| Difference data (4-state / 3-state) | **0.7% / 0.5%** | 82% / 84% | 25% / 0.5% | — |
| Overlapping bands + close rates | 34% | 37–39% | 34% | **none**: rank reads 2, not 3 |

Main points:

- **Difference data are solved only if the ground-state spectrum is known.** α has only a lower bound, so the method also assumes the excitation fraction is known to within 25%.
- **The spread is a reliable error bar** whenever the number of states is right: it matched the actual error on every ambiguous case.
- **NMF is better only for dispersive kinetics**, which no first-order model describes, and there the method raises the lack-of-fit flag.
- **The one silent failure:** when overlapping bands and close rates make three states look like two, every method fits the wrong number of states and nothing flags it.

## 3. Time-resolved crystallography (Fo−Fo)

**Simulation:** a P1 cell (30 × 34 × 38 Å, 400 atoms, B = 20 Å²). A 12-atom chromophore passes through three intermediates, I1 → I2 → I3, with rates 1.0 and 0.03. The data are |F| to 2 Å (10,145 reflections) at 20 delays, with Poisson-like errors and a separately measured, noisy dark dataset. Difference maps are made from ΔF = |F(t)| − |F_dark| with dark phases, inside a 6 Å mask (3,231 voxels).

**Data layout:** this is the same layout as transient spectra. Each delay's masked difference map becomes one column of X (voxels × delays), and the dark map plays the role of g. For real data, all maps must share one grid, mask, dark reference and absolute scale. In particular, maps must not be σ-scaled one at a time.

![Figure 3](fig3_crystallography.png)

**Figure 3.** *Left:* the number of states found from Fo−Fo amplitudes (the draft's route) against masked difference maps, as activation f increases. *Middle:* the activation α recovered by the method follows f/2. *Right:* correlation of each extrapolated intermediate map (ρ_dark + Δρ/α̂) with the true intermediate. Dashed lines show the correlation of the dark map alone.

| Activation f | Fo−Fo S/N | States found (amplitudes / maps) | α / f | Rate error | Extrapolated map CC, I1 / I2 / I3 |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 0.45 | 2 / 3 | 0.53 | 2.1% | 0.96 / 0.95 / 0.94 |
| 0.1 | 0.91 | 3 / 3 | 0.52 | 0.9% | 0.99 / 0.98 / 0.97 |
| 0.2 | 1.8 | 3 / 3 | 0.51 | 0.6% | 1.00 / 0.99 / 0.98 |
| 0.4 | 3.6 | **4** / 3 | 0.50 | 1.1% | 1.00 / 0.99 / 0.98 |
| 0.8 | 7.2 | **5** / **4** | 0.49 | 2.7% | 1.00 / 0.99 / 0.98 |
| Dark map alone | — | — | — | — | 0.95 / 0.69 / 0.37 |

Main points:

- **Use difference maps, not amplitudes.** |F| is not linear in the populations. Once that nonlinearity exceeds the noise, a rank analysis of amplitudes reports 4–5 states instead of 3, at f ≥ 0.4 or at f = 0.2 with low noise.
- **Fo−Fo maps carry about half the true difference density.** The component of the change perpendicular to the dark phase is lost. As a result α̂ ≈ f/2, and there is a 16% floor on the error of any difference map recovered from Fo−Fo data. The minimal-α rule absorbs this factor, so the extrapolated maps come out on the right scale. To estimate the true activation fraction, use about 2α̂.
- **The method recovers what the dark map cannot.** I2 and I3 reach a map CC of 0.97–0.99 from S/N ≈ 1 upward, against 0.69 and 0.37 for the dark map. The small I1 change (0.4 Å) barely improves on the dark map.
- **Lack of fit flags the amplitude nonlinearity at f = 0.8** (1.031, against 1.005–1.009 elsewhere). NMF fails on these signed maps (74–82% error).

## 4. How many delays are needed?

This uses the same crystal at f = 0.2. Delays are log-spaced over 0.03–1000 (4.5 decades), and the method is given n = 3. Four scenarios:

- **A:** fixed data per delay.
- **B:** fixed total beamtime, so per-delay noise grows as √N.
- **C:** linearly spaced delays.
- **D:** 8 random rate pairs (k₁ = 0.1–10, k₂ 10–300× slower), so the delay grid is not tuned to the kinetics.

![Figure 4](fig4_number_of_delays.png)

**Figure 4.** *Left:* worst-case rate error. *Middle:* worst-case CC of the I3 map. *Right:* number of states found, with the noise unknown (Gavish–Donoho) and with it known from a dark–dark difference map.

| Delays | Worst rate error, A / B | Unknown kinetics (D): median / worst rate error | D: worst I3 CC | States found (noise unknown / known) |
| --- | --- | --- | --- | --- |
| 3 | 80% / 620% | 190% / 3,200% | 0.39 | 1 / 3 |
| 4 | 2.4% / 1.2% | 8% / 63% | 0.95 | 1–2 / 3 |
| 5 | 3.5% / 1.6% | 2.3% / 6.5% | 0.95 | 2 / 3 |
| 6 | 4.1% / 2.3% | 1.1% / 3.9% | 0.83* | 3 / 3 |
| 10 | 2.1% / 1.4% | 2.1% / 2.8% | 0.96 | 3 / 3 |
| 20 | 1.0% / 1.0% | 0.9% / 2.5% | 0.96 | 3 / 3 |
| 50 | 0.5% / 0.9% | 0.5% / 1.1% | 0.96 | 3 / 3 |

\* One run (τ₂ ≈ 100). Its larger spread (0.15, against a typical 0.09) flagged it.

Main points:

- **Three delays carry no kinetic information,** since any three maps fit exactly. Four work only when no lifetime falls between widely spaced delays. From 5–6 delays, recovery matches 50 delays.
- **At fixed beamtime, fewer and better delays are no worse.** Past about 6 delays, extra delays are better traded for more data per delay.
- **Linear spacing fails at every count tested,** up to 20 (rate errors of 91–27,000%), because the second delay comes after the fast step is over.
- **Counting the states without a noise estimate needs about 6 delays.** With the noise level from a dark–dark map, the count is right from 3.

**Rule of thumb for a series like this:** at least n + 3 delays, log-spaced at about 1.5 per decade, from below the fastest expected lifetime to at least 3× the slowest, plus a dark–dark map for the noise level.

## 5. Real protein models: TtCarH

This repeats the crystallography test with the deposited TtCarH time-resolved models: dark 9S06, plus 9S08 (10 ns), 9S09 (300 ns), 9S0A (100 µs), 9S0B (3 ms) and 9S0J (10 ms). Details and scripts are in `pdb_modelling/` (see its README).

**Simulation:**
- **Ensembles:** for each delay, one model in which each state is a set of alternate conformers whose occupancy is that state's population. The kinetics are sequential, dark → I1 → … → I5, with lifetimes of 1 ns, 55 ns, 5.5 µs, 550 µs and 5.5 ms.
- **Data:** exact structure factors to 1.5 Å, with no measurement errors.
- **Difference maps:** light-minus-dark FoFo maps from Xtrapol8, and Fo−Fo maps with dark phases for the analysis.

**Cleaned models.** The deposited intermediates differ from dark at almost every atom (median 0.3–0.45 Å, probably refinement noise). At full activation, that drove large |F| nonlinearity. The cleaned models are dark everywhere except the cofactors and 15–17 residues per intermediate around them, which move consistently in at least 3 of the 4 chains.

![Figure 5](fig5_ttcarh_populations.png)

**Figure 5.** Populations for the final run: full activation, starting from dark, 28 delays from 100 ps to 100 ms.

![Figure 6](fig6_ttcarh_clean_darkstart.png)

**Figure 6.** Cleaned models, full activation, starting from dark. *Left:* singular values of each data representation. *Middle:* true populations (lines) and recovered populations (dots). *Right:* correlation of the extrapolated intermediate maps with the true maps, against the dark map alone.

| Cofactor mask | Deposited, f = 0.3 | Deposited, f = 1 | Cleaned, starts dark, f = 1 |
| --- | --- | --- | --- |
| Lifetimes found (true 1 ns / 54.8 ns / 5.48 µs / 548 µs / 5.48 ms) | – / 55 ns / 5.46 µs / 576 µs / 5.39 ms | – / 55 ns / 5.52 µs / 796 µs / 5.11 ms | 0.97 ns / 54.4 ns / 5.49 µs / 638 µs / 5.22 ms |
| Population curves (cosine with truth) | 1.0000 | 0.998 | 0.9997 |
| Difference-map error (best possible from Fo−Fo) | 52% (52%) | 60% (60%) | 44% (44%) |
| Extrapolated map CC, I1–I5 (dark map alone) | 0.92–0.97 (0.81–0.93) | 0.91–0.97 (0.81–0.93) | 0.97–0.99 (0.85–0.95) |
| R_iso, pure states vs dark | 0.25–0.36 | 0.25–0.36 | 0.14–0.21 |

Main points:

- **On real structures the kinetics are recovered,** including the formation of I1 from dark. With cleaned models all five lifetimes are right to within 5%, except the I3 → I4 step at 16% (I3 and I4 are the most similar pair of states).
- **The method reaches the Fo−Fo limit.** Its difference-map error equals the best possible given the true populations, in every run. The remaining error (44% for cleaned models) is the loss from using dark phases, which no analysis of light-minus-dark maps can avoid. The unconstrained target fit is worse (53%).
- **Higher activation does not help without measurement errors; it only adds |F| nonlinearity.** Model noise in the deposited intermediates doubles that nonlinearity.
- **The extrapolated intermediate maps improve clearly on the dark map,** and the active-site chemistry is readable in raw and recovered maps alike: Co–C5′ homolysis, adenosyl displacement, and the loss of 5′-deoxyadenosine by I5.

![Figure 7](fig7_ttcarh_deposited_f0.3.png)

**Figure 7.** The same analysis with the deposited models at 30% activation, starting in I1.

![Figure 8](fig8_ttcarh_cobalamin_maps.png)

**Figure 8.** Difference-map slices through the chain A cobalamin site (deposited models, f = 0.3): true difference, raw Fo−Fo at the delay where each intermediate peaks, and recovered map, contoured at ±3σ and ±5σ.

## 6. Realistic measurement errors: what the experiment needs

With realistic errors, the TtCarH series behaves very differently from the error-free case. The method still reaches the Fo−Fo limit wherever the kinetics are recoverable. But how many delays and how much activation an experiment needs now depends strongly on the resolution of the data. At 1.5–1.8 Å, 15–20 delays and 20–70% activation are enough. At the 2.0–2.3 Å of the real TtCarH data, 30% activation is not enough even with 40 delays, and 50–70% activation is needed. From 2.6 Å no setting tested is reliable.

### Error model

The errors are calibrated on the measured 9S06 dark intensities (`pdb_modelling/error_model.py`):

- **Form:** σ(I)² = a + g·I + (ε·I)² in each resolution shell, for the background, counting and multiplicative terms.
- **Anisotropy:** the crystal's anisotropic falloff, a relative B of +10 Å² along b* and −10 Å² along c*.
- **Amplitudes:** French–Wilson.

The model reproduces 9S06's ⟨I/σ⟩ in every shell (87 down to 1.8), and the 3–30× larger relative error of weak reflections compared with strong ones in the same shell.

A crystal at resolution d is a **PDB-median crystal**, from 83,000 X-ray entries in `formatted_pdb_table.xlsx`:

- every atom's B is shifted so the mean B equals the PDB median at d (about 6.0·d^2.2: 19 Å² at 1.5 Å, 30 Å² at 2.0 Å);
- the errors are scaled so that the overall and outer-shell ⟨I/σ⟩ equal the PDB medians at d (about 12–17 and 2.4–2.9).

The dark dataset is measured once, and its noise is shared by every light-minus-dark difference; each delay is measured independently. The light-induced Fo−Fo signal-to-noise is about 0.7 at 30% activation, at every resolution.

### Sweeps at 1.5 Å

![Figure 9](fig9_sweeps_with_errors_1p5A.png)

**Figure 9.** The three sweeps at 1.5 Å, with errors (blue: median, interquartile range and range of 10 replicates) and without (grey dashed).

| | Perfect data | With errors |
| --- | --- | --- |
| Delays for every lifetime within 10% | 8 | 15–20 (8/10 replicates), 28 (10/10) |
| Best activation for the kinetics | lowest (no noise, so only nonlinearity matters) | 30–50% (2.5–3.2% worst lifetime error); 10% or less fails, 100% is 10% off |
| Difference-map CC (worst state), 30% activation | 0.91 | 0.71 (Fo−Fo limit 0.71) |
| Extrapolated maps beat the dark map | always | only from about 30% activation and about 20 delays |

### Resolution × delays and resolution × activation

This uses 102 grid points × 10 replicates = 1,020 simulated experiments, run on ra (`ra_resolution_grid/`). A replicate is "reliable" when every lifetime is within 10% of the truth. Five runs failed with a singular-matrix error, all at points where the method was already failing, and they count as not reliable.

![Figure 10](fig10_resolution_design.png)

**Figure 10.** (a, b) Fraction of reliable replicates over resolution × number of delays (30% activation) and resolution × activation (28 delays); cells at 80% or more are outlined. (c) Fewest delays needed. (d) The activation window.

| Resolution | Fewest delays, 80% of replicates reliable (30% activation) | Fewest delays, 50% reliable | Activations with 80% reliable (28 delays) |
| --- | --- | --- | --- |
| 1.5 Å | 15 | 10 | 20, 30, 50, 70% |
| 1.8 Å | 20 | 15 | 30, 50, 70% |
| 2.0 Å | not reached (best 70%) | 15 | 50, 70% |
| 2.3 Å | 40 | 15 | 50, 70% |
| 2.6 Å | not reached (best 60%) | 28 | none (best 60% at 50%) |
| 3.0 Å | not reached (best 40%) | not reached | 70% |

Main points:

- **Lower resolution needs more delays and higher activation.** At 1.5–1.8 Å the design is forgiving. At 2.0–2.3 Å, where the real TtCarH data are, raising activation to 50–70% is more effective than adding delays.
- **Some settings fail at every resolution:** 10% activation or less, 7 delays or fewer, and full activation, which is at most 50% reliable because the |F| nonlinearity takes over.
- **The loss at low resolution isn't weaker data.** The overall Fo−Fo signal-to-noise is about 0.7 at every resolution, by design of the PDB-median crystals. What changes is the number of independent reflections carrying that signal.
- **The difference-map CC stays about 0.7 at every resolution.** It is measured against truth maps at the same resolution, so it shows how much of the recoverable information was recovered, not how much detail can be seen.
- **Uncertainty:** with 10 replicates, a fraction reliable has a one-sigma uncertainty of about ±15% near 50%. Neighbouring cells (2.0 against 2.3 Å) differ within that noise; the trends across the grid are robust.

## 7. Limitations

- **Error model.** It is calibrated on one dataset (9S06) and scaled to PDB medians from entries up to March 2017, which are mostly cryo and synchrotron data. At 2.4–2.9 Å, the simulated data have about half the real fraction of negative intensities. Errors from scaling between datasets, non-isomorphism and refined (rather than true) dark phases are not included.
- **The error bar does not work under noise for 6 states.** The search in `resolve.py` finds only one feasible solution, so the spread is 0. One matrix inversion is also unprotected; that caused the 5 failed runs.
- **The cleaned-model residue selection is rule-based** and needs expert review (`pdb_modelling/states_clean/changed_residues.csv`).
- **Synthetic data only.** The crystal is a toy model: no symmetry, no scaling or partiality errors, complete isotropic data, and true dark phases. Each of these would add error.
- **Narrow tests of the number of delays.** They cover 3 intermediates in a chain, with n and p₀ given. Branched or reversible mechanisms, or more states, will need more delays.
- **Rate uncertainty from the global fit is not propagated into the error bar.** As a result, the spread runs slightly low on the noisiest and shortest-window data (16% against an actual 18%).
- **Wrong number of states.** When the apparent rank is lower than the true number of states, no method here detects it.

## 8. Next steps

1. Test on a real Fo−Fo series and on one real transient-absorption dataset. This needs a loader for CCP4/MRC maps plus a dark map and a mask.
2. Fix the error-bar search under noise (start the edge-seeking optimisations from the feasible solution), propagate rate uncertainty into it, and guard the matrix inversion that failed in 5 runs.
3. Rerun the delay-count study for 4–5 intermediates and for branched mechanisms.

## Reproducing

From the repository root:

```
.venv/bin/python resolve_examples.py      # Figure 1
.venv/bin/python bench_resolve.py         # Figure 2  (~2 min, 8 cores)
.venv/bin/python crystal.py && .venv/bin/python crystal_plot.py   # Figure 3  (~1 min)
.venv/bin/python crystal_timepoints.py    # Figure 4  (~4 min)
.venv/bin/python -m pytest -q             # 27 tests
cd pdb_modelling && ../.venv/bin/python sweep.py delays_noisy activation_noisy resolution_noisy --seeds 10 \
    && ../.venv/bin/python plot_noisy_sweeps.py                           # Figure 9 (~8 h on 8 cores)
```

Figure 10 comes from the ra grid: see `ra_resolution_grid/README.md` (SLURM array; `python aggregate.py && python plot_design.py`).

The scripts write to `figures/`; the copies here are the versions cited above. Raw numbers are in `results/`.
