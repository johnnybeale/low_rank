# Outstanding work on the paper (as of 2026-11-30)

## Results 3.3: decision guide (main remaining section)
- **Text:** 3.3 "Feasibility of a kinetic analysis during a trMX beamtime" has only its opening paragraph ("two final
  variables need to be considered"). Typo there: "compatible a kinetic-fit" should be "compatible with a kinetic-fit".
- **Content**, from the calibrated runs:
  - calibration against the real CarH 10 ns test;
  - 3-day budget;
  - lifetime error by resolution x occupancy;
  - more delays help;
  - snapshots vs series;
  - example cases rather than rules.
- **Figure:** draft `planning/drafts/fig_decision_guide.pdf`, Prism tables `planning/drafts/csv/prism_dg_*.csv`.
  Needs a Prism version, then insertion with a caption.
- **Decisions:**
  - section length: one figure or two (the earlier "part 2" drafts, i.e. measured-ratio panels and beamtime
    examples, are probably superseded);
  - whether the snapshot option stays in the main figure or moves to the SI;
  - whether the CarH test itself (Xtrapol8 occupancy 25-30 %, R_iso half-set match) goes in the main text or the SI.
- **3.1 cross-reference `\S\ref{...}`** ("qFoFo more robust than dF/sigma"): needs a target, and the claim needs
  checking against the data. The decision-guide runs used qFo-Fo only, so the comparison with dF/sigma has to come
  from the design grids, or be softened.
- **3.2:**
  - Fig. occ-delays caption says "interquartile range" but the range is plotted.
  - "Supplementary Table Sx" (1/sigma weighting at 1.0 A) still has to be made.

## Methods
- **Experiment design (2.6):** the fixed-beamtime paragraph still describes the old scheme, with N_p counted in
  units of the donor dataset. Replace it with:
  - the CarH noise calibration, k = 3.8 sqrt(16k/n), checked against the half-set and on/off R_iso to 2.5, 3.0
    and 4 A;
  - the 3-day budget (72 h x 36k/h, half dark, pooled);
  - no systematic floor, because the dark is interleaved;
  - the snapshot strategies: five delays at the intermediate maxima, or the whole budget at I2.
- **Data quality:** French-Wilson R_iso after scaling; ratio = light-dark / matched noise baseline (one delay's dark
  vs the pooled dark). chi is defined but probably no longer used.
- **Real-data test:** if used, describe:
  - CarH 200 nJ 10 ns data (crystal numbers, P2(1)2(1)2(1), 2.5 A);
  - dark model refinement (R 0.152 / 0.221);
  - Xtrapol8 settings and occupancy estimate.
- **Error-free paragraph (Xtrapol8 inputs at 1.5 A):** long, and those results are not in the Results. Cut or move
  to the SI. It still carries the `\planned{... b/2 ...}` note.
- **Scoring:**
  - "within tolerance" and Clopper-Pearson intervals may no longer be used; check;
  - add the map CC used for the snapshots;
  - mention the paired Wilcoxon tests with Holm correction used in 3.1.
- **CKD output list:** if "spread" is not reported anywhere, simplify it.
- **1/sigma weighting test (3.2):** needs one Methods sentence.

## Discussion
Empty. Suggested threads:
- when kinetics is achievable (occupancy and resolution set the limit);
- why splitting the beamtime over more delays does not hurt;
- snapshots vs series;
- the R_iso ratio as a pilot-test guide, and its limits;
- limitations: one system, ideal log-spaced scheme, no between-run systematic errors (batch effect seen between the
  CarH runs), q weighting at 1.0 A, simulated vs real noise;
- comparison with current practice (Xtrapol8 occupancy, SVD studies).

## Conclusions
Empty. 3-5 sentences: recommended data type (qFo-Fo), thresholds, the guide.

## Front and back matter
- **Abstract:** still "blah".
- **Introduction:**
  - the last paragraph promises noise level and extrapolated maps; check it matches what is finally shown;
  - typo "The \qFoFo{} data type and then probed".
- **Placeholders:** affiliations (Beale, Appleby, Lane), data availability URL/DOI, disclosure statement, AI-use
  statement (check journal policy), funding.
- **References:** check the bibliography once the Discussion is written.

## SI
- **Done:**
  - Table S1, error donors;
  - Fig. S1, error-free data types.
- **To make:**
  - per-input figures, "Supplementary Figures S1-S30" in 3.1. Renumber, since S1 is now taken; choose all 30 or a
    representative subset (Prism tables from `scripts/si_prism.py` exist for one example);
  - Supplementary Table Sx: 1/sigma vs q weighting at 1.0 and 1.5 A;
  - possibly the noise calibration against the real CarH data (R_iso table, Xtrapol8 occupancy);
  - possibly the snapshot comparison at all resolutions (`decision_guide/maps_summary.csv`);
  - possibly the full decision-guide table for 10/20/30 delays (`decision_guide/summary.csv`);
  - possibly the noise-level and occupancy x noise grids from 2.6, if not in the main text.
- **Numbering:** final S-numbering and cross-references at the end.

## Housekeeping
- Superseded drafts in `planning/drafts/` (3-day with 2 % floor, beamtime examples, measured-ratio panels): keep or
  prune.
- `figures/low-rank.prism` is now in git; commit it after each Prism session.

Suggested order: 3.3 text and figure, then the Methods 2.6 rewrite, then Discussion and Conclusions.
