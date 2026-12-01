# Outstanding work on the paper (as of 2026-12-01)

Draft: `paper/main.tex` (branch `paper-draft`, identical to `main`). Figures are made in Prism (`paper/figures/low-rank.prism`)
and Keynote. The Prism tables are in `paper/planning/drafts/csv/`.

## Status
| Section | State |
|---|---|
| Introduction | Written; check the last paragraph against the final Results. Typo "The \qFoFo{} data type and then probed". |
| Methods | 2.1 CKD, 2.2 test system, 2.3 measurement errors (deposited-dataset errors; counting errors), 2.4 scoring: written, past tense. The old "Inputs" and "Experiment design" subsections were removed. |
| Results 3.1, 3.2 | Written, with figures. Small fixes listed below. |
| Results 3.3 | Written, with both figures done: Fig. riso-fit (beamtime schemes + R_iso ratio vs lifetime error) and Fig. decision (heat maps for 10/20/30 delays, 10 % boundary). Text needs a language pass. |
| Discussion | Empty. |
| Conclusions | Empty. |
| Abstract | "blah". |
| SI | Table S1 (error donors) and Fig. S1 (error-free data types) done; the rest still to make. |

## Results
- **3.1**
  - `\S\ref{sec:inputs}` (line ~269) points to the removed Methods subsection.
  - `\S\ref{...}` placeholder (qFo-Fo more robust than dF/sigma): needs a target, or the claim softened.
  - "Supplementary Figures S1-S30": choose all or a subset. S1 is now taken, so renumber.
- **3.2**
  - Fig. occ-delays caption says "interquartile range": check it against what is plotted (it may be the range).
  - "Supplementary Table Sx" (1/sigma vs q weighting at 1.0 and 1.5 Å) still to make.
- **3.3** (language and facts):
  - "compatible a kinetic-fit" → "compatible with a".
  - "The number of delays … were 28 and 30 %": panel (a) used 28 delays, panel (b) used b = 30 %.
  - "whether how" (start of the 2nd paragraph).
  - `\planned{ref. errors modelling in methods section}` → `\S\ref{sec:errors-counting}`.
  - "Nearly everyday resolution … drop in lifetime error as the SNR increases from the decrease in number of delays" has
    the direction reversed: more delays (lower SNR per dataset) give *lower* lifetime errors. Also "the the".
  - Table `tab:beamtime`: 100 Hz with 30 % indexing gives 108,000 indexed patterns per hour, not 36,000. 36,000/h
    corresponds to 10 % at 100 Hz. Fix the rate or the percentage.
  - The snapshot comparison was dropped from the text. The runs exist (`planning/drafts/decision_guide/maps_summary.csv`)
    if it is wanted for the Discussion or the SI.

## Methods
- **Data types:** with "Inputs" removed, the six data types (Fo-Fo, qFo-Fo, dF, dI, dF/sigma, dI/sigma), the q-weight
  equation and the 1/sigma weighting used in 3.1-3.2 are not defined anywhere. A short subsection (q-weight equation plus
  one sentence per simulation grid) is probably needed.
- **k0 = 3.8** (2.3, counting errors) has no stated origin. Half a sentence would do: it was set so the simulated data
  match the R_iso of a CarH test experiment (half-set and on/off R_iso to 2.5-4 Å).
- **2.1:** "all molecule are dark" → "molecules". The output list (spread, rate ranges, lack of fit) is not used in the
  Results; consider cutting to the point estimate.
- **2.2:**
  - "approximately an order of magnitude after this" contradicts "two decades apart" (lifetimes 1 ns, 54.8 ns,
    5.48 µs, 548 µs, 5.48 ms). There is also a stray ")" and "makes them".
  - `\cite{gemmi} \cite{Wojdyr2022}` → "gemmi \cite{Wojdyr2022}". The gemmi key is undefined.
  - `\planned{Figure showing CarH structures with different atomic motions}`.

## Discussion (empty): suggested threads
- When kinetics are achievable: occupancy first, then resolution, set the limit (Fig. decision).
- Splitting a beamtime over more delays does not hurt the kinetics, even though each dataset looks weaker (Fig. riso-fit b).
- The R_iso ratio as a guide during a beamtime, and its limits.
- Snapshots vs a series, if kept.
- Limitations:
  - one system;
  - an ideal, log-spaced scheme;
  - no systematic error between runs (a batch effect was seen between the real CarH runs);
  - q weighting at 1.0 Å;
  - simulated vs real errors.
- Comparison with current practice (Xtrapol8 occupancy, SVD studies).

## Conclusions, abstract, back matter
- **Conclusions:** 3-5 sentences covering the recommended data type (qFo-Fo), the thresholds and the beamtime guidance.
- **Abstract:** to write.
- **Placeholders:**
  - affiliations (Beale, Appleby, Lane);
  - repository URL / DOI;
  - competing interests;
  - AI-use statement (check the journal policy);
  - funding.
- **References (TJ, please check):** go through every citation in `main.tex` and the `.bib` file:
  - each reference supports the statement it is cited for;
  - authors, year, journal, volume, pages and DOI are correct;
  - undefined keys are fixed (currently `gemmi`);
  - `.bib` entries that are never cited are removed;
  - key work is not missing (e.g. Xtrapol8, SVD/kinetic analyses of time-resolved crystallography, serial crystallography
    error statistics);
  - the format follows the Philosophical Magazine style.

  Repeat the check once the Discussion is written.

## SI
- **To make:**
  - per-input figures (renumbered);
  - Table Sx (1/sigma vs q weighting).
- **Optional:**
  - snapshot comparison;
  - full decision-guide table (`planning/drafts/decision_guide/summary.csv`);
  - noise-level and occupancy x noise grids, if they are still wanted after the Methods cut.
- **Final:** S-numbering and cross-references at the end.

## Housekeeping
- `figures/ta-example.jpeg` (4.9 MB) is untracked: decide whether to keep it out of git.
- Superseded drafts in `planning/drafts/`: keep or prune.
- Commit `figures/low-rank.prism` after each Prism session.

Suggested order: 3.3 language pass and Methods fixes, then Discussion and Conclusions, then the abstract and the SI.
