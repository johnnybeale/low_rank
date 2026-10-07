#!/usr/bin/env python3
"""Experimental-design figure from the resolution grids (reads summary/grid_summary.csv).

(a) resolution x number of delays, (b) resolution x activation: fraction of the 10
replicates in which every lifetime is within 10 % of the truth (method failures count
as not reliable); cells with >= 80 % outlined.
(c) fewest delays giving >= 50 % / >= 80 % reliable replicates, per resolution.
(d) activations giving >= 50 % / >= 80 % reliable replicates, per resolution.

Run:  python plot_design.py  -> summary/design_map.png
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2 = "#222222", "#5f5f5a"
BLUE, LIGHT = "#2a78d6", "#9ec5f4"

rows = list(csv.DictReader(open(os.path.join(HERE, "summary", "grid_summary.csv"))))
for r in rows:
    for k in ("dmin", "frac_reliable"):
        r[k] = float(r[k])
    r["n_delays"] = float(r["n_delays"]) if r.get("n_delays") else None
    r["f"] = float(r["f"]) if r.get("f") else None
RES = sorted({r["dmin"] for r in rows})


def grid(name, key):
    g = [r for r in rows if r["grid"] == name]
    ys = sorted({r[key] for r in g})
    Z = np.full((len(ys), len(RES)), np.nan)
    for r in g:
        Z[ys.index(r[key]), RES.index(r["dmin"])] = r["frac_reliable"]
    return ys, Z


def heat(ax, ys, Z, ylab, yfmt, title, sub):
    ax.imshow(Z, cmap="Blues", vmin=0, vmax=1, aspect="auto", origin="lower")
    for i in range(len(ys)):
        for j in range(len(RES)):
            v = Z[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if v >= 0.6 else INK)
            if v >= 0.8:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
    ax.set_xticks(range(len(RES)), [f"{d:g}" for d in RES])
    ax.set_yticks(range(len(ys)), [yfmt.format(y) for y in ys])
    ax.set_xlabel("resolution of the crystal (Å)", fontsize=9, color=INK2)
    ax.set_ylabel(ylab, fontsize=9, color=INK2)
    ax.set_title(title, fontsize=10.5, loc="left", color=INK, pad=18)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")
    ax.tick_params(labelsize=8, colors=INK2)


fig, axes = plt.subplots(2, 2, figsize=(13, 10.5), gridspec_kw=dict(height_ratios=[1.25, 1]))
yd, Zd = grid("res_x_delays", "n_delays")
ya, Za = grid("res_x_activation", "f")
heat(axes[0, 0], yd, Zd, "number of delays (log-spaced, 100 ps – 100 ms)", "{:g}",
     "(a) Delays needed at each resolution", "30 % activation; % of 10 replicates with all lifetimes within 10 %; "
     "outlined ≥ 80 %")
heat(axes[0, 1], ya, Za, "activation fraction", "{:.0%}",
     "(b) Activation that works at each resolution", "28 delays; % of 10 replicates with all lifetimes within 10 %; "
     "outlined ≥ 80 %")

# (c) fewest delays for >= 50 % / >= 80 %
ax = axes[1, 0]
x = np.arange(len(RES))
top = max(yd) * 1.6
for thr, col, mk, lab in ((0.5, LIGHT, "o", "≥ 50 % reliable"), (0.8, BLUE, "s", "≥ 80 % reliable")):
    vals = []
    for j in range(len(RES)):
        ok = [yd[i] for i in range(len(yd)) if Zd[i, j] >= thr]
        vals.append(min(ok) if ok else np.nan)
    v = np.array(vals, float)
    ax.plot(x, v, marker=mk, color=col, lw=2, ms=8, mec="white", label=lab, zorder=3)
    for j in np.where(np.isnan(v))[0]:
        ax.annotate("not reached\nwith 40", (j, top), ha="center", va="top", fontsize=7.5, color=col,
                    xytext=(0, 0), textcoords="offset points")
        ax.plot([j], [top * 0.93], marker="^", color=col, ms=7)
ax.set_yscale("log")
ax.set_yticks([6, 8, 10, 15, 20, 28, 40], ["6", "8", "10", "15", "20", "28", "40"])
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylim(5.5, top * 1.05)
ax.set_xticks(x, [f"{d:g}" for d in RES])
ax.set_xlabel("resolution of the crystal (Å)", fontsize=9, color=INK2)
ax.set_ylabel("fewest delays needed", fontsize=9, color=INK2)
ax.set_title("(c) Fewest delays needed (30 % activation)", fontsize=10.5, loc="left", color=INK)
ax.legend(fontsize=8.5, frameon=False, loc="upper left")

# (d) activation window for >= 50 % / >= 80 %
ax = axes[1, 1]
for thr, col, w, lab in ((0.5, LIGHT, 0.34, "≥ 50 % reliable"), (0.8, BLUE, 0.16, "≥ 80 % reliable")):
    for j in range(len(RES)):
        ok = [ya[i] for i in range(len(ya)) if Za[i, j] >= thr]
        for f in ok:   # one block per activation level that passes (window may have gaps)
            k = ya.index(f)
            lo = np.sqrt(ya[k - 1] * f) if k > 0 else f / 1.3
            hi = np.sqrt(ya[k + 1] * f) if k < len(ya) - 1 else f * 1.3
            ax.fill_between([j - w, j + w], lo, hi, color=col, lw=0, label=lab if (j == 0 and f == ok[0]) else None)
        if not ok:
            ax.text(j, 0.12, f"no activation\n≥ {thr:.0%} reliable", ha="center", va="center", fontsize=7.5, color=col)
ax.set_yscale("log")
ax.set_yticks(ya, [f"{f:.0%}" for f in ya])
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylim(0.04, 1.3)
ax.set_xticks(x, [f"{d:g}" for d in RES])
ax.set_xlim(-0.6, len(RES) - 0.4)
ax.set_xlabel("resolution of the crystal (Å)", fontsize=9, color=INK2)
ax.set_ylabel("activation fraction", fontsize=9, color=INK2)
ax.set_title("(d) Activation window (28 delays)", fontsize=10.5, loc="left", color=INK)
h, l = ax.get_legend_handles_labels()
seen = {}
for hh, ll in zip(h, l):
    seen.setdefault(ll, hh)
ax.legend(seen.values(), seen.keys(), fontsize=8.5, frameon=False, loc="lower right")

for a in axes[1]:
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(labelsize=8, colors=INK2)
    a.grid(color="#ececea", lw=0.6)
    a.set_axisbelow(True)
fig.suptitle("TtCarH with realistic errors: how data resolution sets the number of delays and the activation needed\n"
             "PDB-median crystal at each resolution (mean B and ⟨I/σ⟩), cleaned models, starts dark, 10 replicates per "
             "point; method failures count as not reliable", fontsize=10.5, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=3)
fig.savefig(os.path.join(HERE, "summary", "design_map.png"), dpi=150)
print("wrote summary/design_map.png")
