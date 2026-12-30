# Figure data for GraphPad Prism

Run `python -m paper.scripts.ta_figure` from the repository root to rebuild Figure 1 and its SVD and NMF tables. The original simulation and kinetic fits from `paper/scripts/ta_tutorial.py` retain their four-panel filenames. The panel column below follows the six-panel manuscript figure. Figures 2–7 come from `paper/scripts/make_figures.py`. Headers are ASCII, and resolution columns are written as `1.5A`.

| Panel | File | Prism table | Notes |
| --- | --- | --- | --- |
| 1a | `fig1a_data_matrix` | Grouped (heat map) | Delays in rows, wavelengths in columns. Data from A<->B->C (k12 = k21 = 1, k23 = 0.05 per ps); all of Fig. 1 uses this one dataset. |
| 1a | `fig1a_data_matrix_prism` | Grouped (heat map) | Same model (A<->B->C) on a regular grid for Prism: 121 delays at exactly 24 per decade (0.01–1000 ps, longest first), 301 wavelengths at 1 nm. Row titles only at decades, column titles only every 50 nm. Made by `scripts/prism_heatmap.py`. |
| 1b | `fig1b_svd` | XY | Plot the first 12 relative singular values of the 1a difference matrix on a logarithmic vertical axis. |
| 1c | `fig1b_DAS` | XY | Decay-associated spectra. |
| 1d | `fig1d_nmf` | XY | Absolute spectra after restoring the ground state. Plot the lowest-residual solution as solid lines, the true spectra as dashed lines and shade the pointwise range across starts. |
| 1d | `fig1d_starts` | Column | RMS residual as a percentage of peak absolute ΔA and relative spectral errors (%) after matching and scaling each solution. |
| 1e, 1f | `fig1c_sequential_fit`, `fig1d_reversible_fit` | XY | Sequential and reversible schemes. Plot `EADS_*` (fitted spectra) as solid lines and `true_*` as dashed. Both include the ground-state spectrum. |
| 1e, 1f (residual strips) | `fig1c_residual`, `fig1d_residual` | XY | RMS residual over delays at each wavelength, % of max abs(Delta A). Plot `noise_level_pct` as a dotted reference line. |
| 1e, 1f (optional) | `fig1c_residual_matrix_sequential`, `fig1d_residual_matrix_reversible` | Grouped (heat map) | Full residual, data minus fit, delays in rows and wavelengths in columns, if you prefer a residual map to the RMS strip. |
| 2a, 2b | `fig2a_difference_data`, `fig2b_reversible_step` | XY | Each spectrum is scaled to a maximum of 1, with no vertical offset. Band low/high is the feasible band. |
| 3a | `fig3a_number_of_states` | XY | Mean rank over 2 seeds. |
| 3b | `fig3b_scale_factor` | XY | One column per seed, plus the two reference lines. |
| 3c | `fig3c_extrapolated_maps` | XY | X is `snr`. Each row is one run. Dark-map columns give the dashed lines. |
| 4a–4c | `fig4a_...`, `fig4b_...`, `fig4c_...` | XY | 4a is a fraction (1 = 100%). 4a, 4b: worst seed per point. 4c: mean of 4 seeds. |
| 5a | `fig5a_singular_values` | XY | First 12 of 28 components. |
| 5b | `fig5b_populations` | XY | Plot `_truth` as lines and `_recovered` as points. |
| 5c | `fig5c_intermediate_maps` | Grouped | |
| 6a, 6b | `fig6a_delays_summary`, `fig6b_activation_summary` | XY | Median, quartiles and the error-free value for each metric. |
| 6a, 6b | `fig6*_<metric>_replicates` | XY | One column per replicate (`rep0`–`rep9`), so Prism can compute its own statistics. Paste as Y replicates. |
| 7a–7d | `fig7a_...` to `fig7d_...` | Grouped (heat map) | Rows are delays or activation; columns are resolution. a–c are counts out of 10. |
| 7e, 7f | `fig7e_each_lifetime`, `fig7f_tolerance` | XY | Counts out of 10 at 28 delays and 30% activation. |
| 7 (all) | `fig7_all_grid_points` | reference | Every grid point in one table, with 95% Clopper–Pearson intervals for the 10% counts. |

- Failed runs count as not within tolerance. In panel 7d they are left out of the rank median.
- In Figure 7, the 28-delay, 30%-activation row is the same 60 runs in both grids.
