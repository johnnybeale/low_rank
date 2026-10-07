"""Resolution vs mean B-factor across the PDB (formatted_pdb_table.xlsx, entries to 2017-03),
with the error model's resolution -> Wilson B relation and the TtCarH structures overlaid.

Run:  ../.venv/bin/python plot_pdb_resolution_B.py  -> pdb_resolution_vs_B.png, pdb_resolution_vs_B.csv
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402

TABLE = "/Users/slave/Documents/psi/projects/pdb/formatted_pdb_table.xlsx"
CACHE = os.path.join(HERE, "sf_data", "pdbtable_res_B.csv")

if os.path.exists(CACHE):
    df = pd.read_csv(CACHE)
else:
    raw = pd.read_excel(TABLE)
    df = pd.DataFrame({"pdb": raw["pdb"],
                       "d": pd.to_numeric(raw["high_resolution"], errors="coerce"),
                       "B": pd.to_numeric(raw["mean b factor"], errors="coerce"),
                       "isigi_high": pd.to_numeric(raw["isigi_high_shell"], errors="coerce"),
                       "xray": raw["experiment type"].astype(str).str.startswith("X-RAY")})
    df.to_csv(CACHE, index=False)
df = df[df.xray & df.d.between(0.6, 4.5) & df.B.between(1, 250)]

# median and quartiles of B per resolution bin
bins = np.arange(0.6, 4.55, 0.1)
cen, med, q1, q3, n = [], [], [], [], []
for lo, hi in zip(bins[:-1], bins[1:]):
    b = df.B[(df.d >= lo) & (df.d < hi)]
    if len(b) >= 30:
        cen.append(0.5 * (lo + hi)); med.append(b.median()); q1.append(b.quantile(0.25))
        q3.append(b.quantile(0.75)); n.append(len(b))
cen, med, q1, q3 = map(np.array, (cen, med, q1, q3))
power = lambda d, c, p: c * d ** p
(c, p), _ = curve_fit(power, cen, med, p0=(10, 2))
pd.DataFrame(dict(d=cen, B_median=med, B_q1=q1, B_q3=q3, n=n)).to_csv(
    os.path.join(HERE, "pdb_resolution_vs_B.csv"), index=False)

fig, ax = plt.subplots(figsize=(9, 6.2))
hb = ax.hexbin(df.d, df.B, gridsize=(90, 70), extent=(0.6, 4.5, 0, 200), bins="log", cmap="Greys",
               mincnt=1, linewidths=0)
ax.fill_between(cen, q1, q3, color="#2a78d6", alpha=0.18, lw=0, label="PDB: interquartile range")
ax.plot(cen, med, color="#2a78d6", lw=2.4, label="PDB: median")
dd = np.linspace(0.8, 4.4, 100)
ax.plot(dd, power(dd, c, p), color="#2a78d6", lw=1, ls="--",
        label=f"fit to median: B = {c:.1f} · d^{p:.2f}")
# error model: Wilson B solved for each resolution (TtCarH, calibrated on 9S06)
em_d = np.array([1.5, 2.05, 2.5, 3.0]); em_B = np.array([35, 55, 70, 101])
ax.plot(em_d, em_B, "o-", color="#eb6834", lw=2, ms=7, mec="white", label="error model (TtCarH, Wilson B solved)")
# TtCarH deposited structures (mean B of the model)
ttc = {"9S06 dark": (2.05, 56.7), "9S08–9S0B": (2.30, 54.0), "9S0J": (2.90, 72.4)}
for lab, (d, B) in ttc.items():
    ax.scatter([d], [B], marker="D", s=55, color="#d55181", edgecolor="white", zorder=5)
    ax.annotate(lab, (d, B), xytext=(6, -3), textcoords="offset points", fontsize=8.5, color="#d55181")
ax.scatter([], [], marker="D", s=55, color="#d55181", label="TtCarH deposited models")
ax.set_xlim(0.6, 4.5)
ax.set_ylim(0, 200)
ax.set_xlabel("high-resolution limit (Å)", fontsize=10, color=fs.INK2)
ax.set_ylabel("mean B-factor of the model (Å²)", fontsize=10, color=fs.INK2)
fs.title(ax, "Resolution vs mean B-factor across the PDB",
         f"{len(df):,} X-ray entries to March 2017 (formatted_pdb_table); grey = entry density (log)")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
cb = fig.colorbar(hb, ax=ax, pad=0.01, shrink=0.8)
cb.set_label("entries per bin", fontsize=8.5, color=fs.INK2)
cb.ax.tick_params(labelsize=8)
fs.clean(ax)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "pdb_resolution_vs_B.png"), dpi=150)
print(f"{len(df)} entries; median fit B = {c:.2f} d^{p:.2f}")
for d0 in (1.5, 2.0, 2.05, 2.5, 3.0):
    i = np.argmin(abs(cen - d0))
    print(f"  d {cen[i]:.2f}: median B {med[i]:.1f} (IQR {q1[i]:.1f}-{q3[i]:.1f}), n {n[i]}")
