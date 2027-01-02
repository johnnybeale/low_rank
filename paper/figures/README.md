# Uniform Wilson B figures and supplementary data

The figure numbers below follow `paper/main.tex`. Run these commands from
the repository root with the packages in `requirements.txt`.

```sh
python -m paper.scripts.wilson_main_figures
python -m paper.scripts.wilson_beamtime_figures
python paper/scripts/errorfree_comparison.py
python paper/scripts/supplementary_inputs.py
```

| Item | Source |
| --- | --- |
| Figures 2 and 3 | [Kinetic medians](../../pdb_modelling/wilson_kinetics/medians.csv), [delay grid](../../pdb_modelling/wilson_design/grid_medians.csv) and [individual fits](../../pdb_modelling/wilson_design/examples.csv). The archived keys `4c` and `4d` correspond to panels 3(c) and 3(d). |
| Figures 4 and 5 | [Beamtime medians](../../pdb_modelling/wilson_design/beam_medians.csv). The script retains the sampling diagram and titles in `scheme_riso_vs_fit.pdf` and replaces the right-hand plot. |
| Figure S1 | [Error-free runs](../si/uniform_errorfree/), with two choices of the uncertainty floor. To repeat the fits, run `python paper/scripts/errorfree_relaxed.py 1.0 1.5 2.0 2.5 3.0` before plotting. |
| Figure S2 and [all six inputs](sup-inputs.pdf) | [Individual fits](../../pdb_modelling/wilson_kinetics/replicates.zip) at 30% occupancy and 28 delays. |
| Table S2 | Median errors in the sorted decay lifetimes from the kinetic medians and the delay grid at 28 delays. |
| Table S3 | Median errors and quartiles for individual steps in the kinetic medians, using `qfofo` and `invsigma` at 30% occupancy. |

The simulations use the [uniform calibration](../../pdb_modelling/wilson_validation/).
All summaries of noisy data use seeds 0–9. Figure 1 and Figure S3 are
independent of the diffraction model. The older Prism and Keynote projects,
the crystallography exports in `csv/` and the individual `si_*` plots in
`paper/si/` predate this calibration.
