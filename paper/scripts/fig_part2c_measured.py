"""Draft 3.3 figure on measurable quantities: lifetime error against the excess of the measured ratio
R_iso(light-dark) / R_iso(dark-dark) over 1, both from data with measurement errors and datasets of the same quality
(light-dark at the delay of largest change).  Quality grid, qFo-Fo, 28 delays, b <= 50 %.
(a) every cell (median of 10 replicates), colour = resolution, open = b = 50 %;
(b) 2.0 A occupancy x measurement error, median and IQR, one line per occupancy.
-> paper/planning/drafts/fig_part2c_measured.pdf/.png + Prism CSVs
"""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "paper/planning/drafts"
RES = [1.0, 1.5, 2.0, 2.5, 3.0]
COL = dict(zip(RES, ["#0b3c7d", "#2a78d6", "#1baf7a", "#c98500", "#d55181"]))
FC = dict(zip([0.05, 0.1, 0.2, 0.3, 0.5], ["#d55181", "#c98500", "#1baf7a", "#2a78d6", "#0b3c7d"]))
rows = []
for f in glob.glob("ra_quality_grid/results/*/[0-9]*.json"):
    j = json.load(open(f))
    if j["n_delays"] != 28 or j["f"] > 0.5:
        continue
    L = np.log1p(np.array(j["inputs"]["FoFo maps, q-weighted"]["lifetime_err_pct"]) / 100)
    q = j["quality"]
    rows.append(dict(point=j["point"], d=j["d"], f=j["f"], k=j["noise_scale"], seed=j["seed"],
                     e=min(100 * (np.exp(np.sqrt(np.mean(L ** 2))) - 1), 1000),
                     ld=100 * q["riso_obs_max"], dd=100 * q["riso_noise"], ratio=q["riso_obs_max"] / q["riso_noise"] - 1))   # excess over noise
r = pd.DataFrame(rows)
c = r.groupby("point").agg(d=("d", "first"), f=("f", "first"), k=("k", "first"), ratio=("ratio", "median"),
                           ld=("ld", "median"), dd=("dd", "median"), e=("e", "median")).reset_index()
on = r[(r.d == 2.0) & r.f.isin(FC) & r.k.isin([0.5, 1, 2, 4, 6, 8])]
s = on.groupby(["f", "k"]).agg(ratio=("ratio", "median"), med=("e", "median"),
                               q1=("e", lambda x: x.quantile(.25)), q3=("e", lambda x: x.quantile(.75))).reset_index()

fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.5), constrained_layout=True, sharex=True, sharey=True)
for d in RES:
    for half, mk in [(False, "o"), (True, "o")]:
        t = c[(c.d == d) & ((c.f == 0.5) == half)]
        ax[0].plot(t.ratio, t.e, mk, ms=4, color=COL[d], mfc="white" if half else COL[d], mew=1.1,
                   label=f"{d:.1f} Å" if not half else None)
ax[0].plot([], [], "o", ms=4, color="#666", mfc="white", label="b = 50 %")
for f, col in FC.items():
    t = s[s.f == f].sort_values("ratio")
    ax[1].errorbar(t.ratio, t.med, yerr=[t.med - t.q1, t.q3 - t.med], fmt="o-", ms=3.5, lw=1.2, capsize=2,
                   color=col, label=f"{100 * f:g} %")
for a in ax:
    a.set(xscale="log", yscale="log", xlabel="R$_{iso}$(light–dark) / R$_{iso}$(dark–dark) − 1")
    a.axhline(10, ls=":", color="k", lw=0.8)
    a.spines[["top", "right"]].set_visible(False)
    a.set_xticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"]); a.minorticks_off()
ax[0].set_ylabel("lifetime error (%)")
ax[0].set_title("(a) all resolutions, b ≤ 50 %, 28 delays", loc="left", fontsize=8.5)
ax[1].set_title("(b) 2.0 Å: occupancy × measurement error", loc="left", fontsize=8.5)
ax[0].legend(fontsize=7, frameon=False)
ax[1].legend(fontsize=7, frameon=False, title="occupancy b", title_fontsize=7)
fig.savefig(f"{OUT}/fig_part2c_measured.pdf"); fig.savefig(f"{OUT}/fig_part2c_measured.png", dpi=150)

# Prism: (a) one table per resolution (ratio, error; b = 50 % in its own column); (b) one row per cell, 10 reps per occupancy
for d in RES:
    t = c[c.d == d].sort_values("ratio")
    pd.DataFrame({"ratio": t.ratio, f"{d:g}A": np.where(t.f < 0.5, t.e, np.nan),
                  f"{d:g}A_b50": np.where(t.f == 0.5, t.e, np.nan)}).to_csv(
        f"{OUT}/csv/prism_part2c_measured_ratio_{d:g}A.csv", index=False, float_format="%.4g")
rr = on.assign(rep=on.groupby(["f", "k"]).seed.rank(method="first").astype(int)).pivot_table(index=["f", "k"], columns="rep", values="e")
rr["ratio"] = s.set_index(["f", "k"]).ratio
out = []
for (f, k), row in rr.iterrows():
    o = {"ratio": row["ratio"]}
    for ff in FC:
        for i in range(1, 11):
            o[f"b{100 * ff:g}_rep{i}"] = row[i] if ff == f else np.nan
    out.append(o)
pd.DataFrame(out).sort_values("ratio").to_csv(f"{OUT}/csv/prism_part2c_measured_occ_noise_reps.csv", index=False, float_format="%.4g")
c.to_csv(f"{OUT}/csv/part2c_measured_cells.csv", index=False, float_format="%.4g")
for lo, hi in [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1), (1, 99)]:
    t = c[(c.ratio >= lo) & (c.ratio < hi) & (c.f < 0.5)]
    print(f"ratio {lo}-{hi}: {len(t)} cells, median error {t.e.median():.1f} %, cells <= 10 %: {(t.e <= 10).mean():.0%}")
