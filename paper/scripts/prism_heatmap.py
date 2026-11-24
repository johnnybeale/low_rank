"""Fig 1(a) data matrix on a regular grid for a GraphPad Prism heat map.

Same model (A <-> B -> C) and noise level as ta_tutorial.py, but on exactly 24 delays per
decade (0.01-1000 ps, 121 rows) so decade labels fall on exact rows.
Wavelength 400-700 nm, 1 nm steps (301 columns), labels every 50 nm.
Rows run longest delay first, so 0.01 ps sits at the bottom of the map.

Run from the repository root:  .venv/bin/python paper/scripts/prism_heatmap.py
"""
import sys

import numpy as np

sys.path.insert(0, ".")
import datasets as ds  # noqa: E402

PER_DECADE = 24
t = np.logspace(-2, 3, 5 * PER_DECADE + 1)
import lowrank as lr  # noqa: E402
K_rev = lr.K_from_edges(3, [(0, 1, 1.0), (1, 0, 1.0), (1, 2, 0.05)])   # A <-> B -> C, as Fig. 1
X, tr = ds.make(K_rev, [1, 0, 0], [450, 530, 610], ground=(500, 40, 1.0), t=t)  # wavelengths x delays
wl = tr["wl"]

rows = X.T[::-1]                    # delays descending
t_desc = t[::-1]
row_titles = [f"{v:g}" if i % PER_DECADE == 0 else "" for i, v in enumerate(t_desc)]
col_titles = [f"{w:g}" if round(w) % 50 == 0 else "" for w in wl]

out = "paper/figures/csv/fig1a_data_matrix_prism.csv"
with open(out, "w") as f:
    f.write(",".join([""] + col_titles) + "\n")   # blank corner + sparse wavelength titles
    for title, r in zip(row_titles, rows):
        f.write(",".join([title] + [f"{v:.6g}" for v in r]) + "\n")
print(out, rows.shape, "labels at rows", [i + 1 for i, s in enumerate(row_titles) if s])
