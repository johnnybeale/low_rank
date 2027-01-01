"""Draft single panel: quality of each dataset vs success of the kinetic analysis (decision_guide summary.csv).
x: R_iso light-dark at one delay (a) or its ratio to the noise (b); y: median lifetime error. One line per sample (resolution x occupancy), points at 10 -> 20 -> 30 delays of the same 3 days.
-> paper/planning/drafts/fig_decision_ratio.pdf/.png, Prism table paper/planning/drafts/csv/prism_dg_ratio_vs_error.csv
   (median and range over replicates as -/+ distances; lifetime errors capped at 1000 %), and the same as one
   Prism data set per sample: ..._by_sample.csv (b = 20, 30 %) and ..._by_sample_all.csv.
   Figure 4b uses ..._by_sample_iqr.csv with separate + and − quartile offsets on both axes.
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decision_guide as dg  # noqa: E402

OUT, CSV = "paper/planning/drafts", "paper/planning/drafts/csv"
INK, MUTED, GRID = "#0b0b0b", "#5f5f5a", "#e1e0d9"
RES_C = {1.5: "#86b6ef", 2.0: "#3987e5", 2.5: "#1c5cab", 3.0: "#0d366b"}      # ordinal ramp
MK = {10: "o", 20: "s", 30: "D"}
S = pd.read_csv(f"{dg.OUT}/summary.csv")
S["riso_pct"] = 100 * S.riso_ld
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED})

fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.8), constrained_layout=True)
for ax, xc, xlab in [(axs[0], "riso_pct", "R$_{iso}$ light–dark at one delay (%)"),
                     (axs[1], "ratio", "R$_{iso}$ light–dark / noise at one delay")]:
    col, ylab, log = "median_err", "median lifetime error (%)", True
    for (d, b), g in S.groupby(["d", "b"]):
        g = g.sort_values("delays")
        y = g[col].clip(upper=1e3) if log else g[col]
        ax.plot(g[xc], y, "-", color=RES_C[d], lw=1.2, alpha=0.8)
        for n, x, yy in zip(g.delays, g[xc], y, strict=True):
            ax.plot(x, yy, MK[n], color=RES_C[d], ms=5, mec="white", mew=0.8)
        if b >= 0.1:
            ax.text(g[xc].iloc[0] + (0.012 if xc == "ratio" else 0.12), y.iloc[0], f"{100 * b:.0f} %", fontsize=6, color=MUTED, va="center")
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    if log:
        ax.set_yscale("log")
        ax.axhline(10, color=MUTED, ls=":", lw=1)
        ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "≥1000"])
axs[0].set_title("(a) against R$_{iso}$", loc="left", fontsize=8)
axs[1].set_title("(b) against the R$_{iso}$ ratio", loc="left", fontsize=8)
h = [plt.Line2D([], [], color=c, lw=2, label=f"{d:.1f} Å") for d, c in RES_C.items()]
h += [plt.Line2D([], [], ls="", marker=m, color=MUTED, label=f"{n} delays") for n, m in MK.items()]
fig.legend(handles=h, loc="outside right center", frameon=False, fontsize=7.5)
fig.suptitle("Same 3 days split over 10 → 20 → 30 delays; labels = occupancy b", x=0.01, ha="left", fontsize=8.5)
fig.savefig(f"{OUT}/fig_decision_ratio.pdf")
fig.savefig(f"{OUT}/fig_decision_ratio.png", dpi=150)
T = S[["d", "b", "delays"]].copy()          # Prism XY: X, -err, +err, Y, -err, +err (median and range of 10 replicates)
T["ratio"], T["ratio_minus"], T["ratio_plus"] = S.ratio, S.ratio - S.ratio_min, S.ratio_max - S.ratio
e = S.median_err.clip(upper=1e3)
T["lifetime_err"], T["err_minus"], T["err_plus"] = e, e - S.min_err.clip(upper=1e3), S.max_err.clip(upper=1e3) - e
T.to_csv(f"{CSV}/prism_dg_ratio_vs_error.csv", index=False, float_format="%.4g")

def _write_staggered(table: pd.DataFrame, path: str, *, iqr: bool = False) -> None:
    """Write one set of Y, +error, −error columns per resolution and occupancy."""
    samples = table.groupby(["d", "b"])
    labels = [f"{d:.1f} Å {100 * b:.0f}%" for d, b in samples.groups]
    x_columns = ["ratio", "ratio +", "ratio −"] if iqr else ["ratio", "ratio err"]
    with Path(path).open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(x_columns + [name for label in labels for name in (label, "+", "−")])
        for index, (_, sample) in enumerate(samples):
            for row in sample.sort_values("delays").itertuples():
                x, y = row.ratio, row.lifetime_err
                if iqr:
                    # The median need not be halfway between the two quartiles.
                    x_errors = [f"{row.ratio_q75 - x:.4g}", f"{x - row.ratio_q25:.4g}"]
                    upper, lower = row.err_q75 - y, y - row.err_q25
                else:
                    # Retain the symmetric X range used by the two older range tables.
                    x_errors = [f"{max(row.ratio_minus, row.ratio_plus):.3g}"]
                    upper, lower = row.err_plus, row.err_minus
                cells = [""] * (3 * len(labels))
                cells[3 * index : 3 * index + 3] = [f"{v:.4g}" for v in (y, upper, lower)]
                writer.writerow([f"{x:.4g}", *x_errors, *cells])


_write_staggered(T[T.b >= 0.2], f"{CSV}/prism_dg_ratio_vs_error_by_sample.csv")
_write_staggered(T, f"{CSV}/prism_dg_ratio_vs_error_by_sample_all.csv")
for c in ("ratio_q25", "ratio_q75"):
    T[c] = S[c]
T["err_q25"], T["err_q75"] = S.err_q25.clip(upper=1e3), S.err_q75.clip(upper=1e3)
_write_staggered(T[T.b >= 0.2], f"{CSV}/prism_dg_ratio_vs_error_by_sample_iqr.csv", iqr=True)
print("written")
