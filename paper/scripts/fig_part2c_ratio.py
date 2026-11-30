"""Draft Fig. 2c with a common x-axis: lifetime error against the signal-to-noise ratio
R_iso(light-dark)/R_iso(dark-dark).  (a) all quality-grid cells (b <= 50 %, 28 delays), median of 10 replicates,
coloured by resolution; (b) the occupancy x noise cells at 2.0 A, median and IQR, one line per occupancy.
-> paper/planning/drafts/fig_part2c_ratio.pdf/.png, Prism CSV paper/planning/drafts/csv/prism_part2c_occ_noise_ratio_reps.csv
"""
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

g = runpy.run_path("paper/scripts/fig_part2_drafts.py")
plt.close("all")
cell, on, COL, RES, OUT = g["cell"], g["on"], g["COL"], g["RES"], g["OUT"]
on = on[on.f.isin([0.05, 0.1, 0.2, 0.3, 0.5])]
FC = dict(zip([0.05, 0.1, 0.2, 0.3, 0.5], ["#d55181", "#c98500", "#1baf7a", "#2a78d6", "#0b3c7d"]))
s = on.groupby(["f", "k"]).agg(ratio=("ratio", "median"), med=("e", "median"),
                               q1=("e", lambda x: x.quantile(.25)), q3=("e", lambda x: x.quantile(.75))).reset_index()
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.4), constrained_layout=True, sharex=True, sharey=True)
for d in RES:
    c = cell[cell.d == d]
    ax[0].plot(c.ratio, c.e, "o", ms=3.5, alpha=0.8, color=COL[d], label=f"{d:.1f} Å")
for f, col in FC.items():
    t = s[s.f == f].sort_values("ratio")
    ax[1].errorbar(t.ratio, t.med, yerr=[t.med - t.q1, t.q3 - t.med], fmt="o-", ms=3.5, lw=1.2, capsize=2,
                   color=col, label=f"{100 * f:g} %")
for a in ax:
    a.set(xscale="log", yscale="log", xlabel="signal-to-noise ratio\nR$_{iso}$(light–dark) / R$_{iso}$(dark–dark)")
    a.axhline(10, ls=":", color="k", lw=0.8)
    a.axvline(1, color="#999", lw=0.8)
    a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("lifetime error (%)")
ax[0].set_title("(a) all resolutions, b ≤ 50 %, 28 delays", loc="left", fontsize=8.5)
ax[1].set_title("(b) 2.0 Å: occupancy × measurement error", loc="left", fontsize=8.5)
ax[0].legend(fontsize=7, frameon=False)
ax[1].legend(fontsize=7, frameon=False, title="occupancy b", title_fontsize=7)
fig.savefig(f"{OUT}/fig_part2c_ratio.pdf"); fig.savefig(f"{OUT}/fig_part2c_ratio.png", dpi=150)

# Prism: one row per (b, k) cell, X = median ratio of the cell, then 10 replicate columns per occupancy
r = on.assign(rep=on.groupby(["f", "k"]).seed.rank(method="first").astype(int))
w = r.pivot_table(index=["f", "k"], columns="rep", values="e")
w["ratio"] = s.set_index(["f", "k"]).ratio
rows = []
for (f, k), row in w.iterrows():
    out = {"ratio": row["ratio"]}
    for ff in FC:
        for i in range(1, 11):
            out[f"b{100 * ff:g}_rep{i}"] = row[i] if ff == f else np.nan
    rows.append(out)
import pandas as pd  # noqa: E402
pd.DataFrame(rows).sort_values("ratio").to_csv(f"{OUT}/csv/prism_part2c_occ_noise_ratio_reps.csv", index=False,
                                                float_format="%.4g")
print(s.round(2).to_string(index=False))
