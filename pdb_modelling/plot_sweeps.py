"""Scorecard figure for the perfect-data sweeps (reads sweeps/<sweep>.json).

Columns: number of delays | activation | resolution.
Rows: worst lifetime error | worst population error | map quality (worst state).
The baseline point (28 delays, 30 %, 1.5 A) is ringed in every column.

Run:  ../.venv/bin/python plot_sweeps.py  -> sweeps/scorecard.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402

D = os.path.join(HERE, "sweeps")
COLS = [("delays", "n_delays", "number of delays (log-spaced, 100 ps – 100 ms)", "log", 28),
        ("activation", "f", "activation fraction", "logpct", 0.3),
        ("resolution", "dmin", "high-resolution limit (Å)", "rev", 1.5)]
BLUE, LIGHT, ORANGE, GREY = "#2a78d6", "#86b6ef", "#eb6834", "#8a8a85"

fig, axes = plt.subplots(3, 3, figsize=(14, 10.5), sharey="row")
for j, (name, key, xlabel, scale, base) in enumerate(COLS):
    path = os.path.join(D, f"{name}.json")
    if not os.path.exists(path):
        continue
    rows = sorted(json.load(open(path)), key=lambda r: r[key])
    x = np.array([r[key] for r in rows], float)
    xb = [i for i, r in enumerate(rows) if np.isclose(r[key], base)]

    def ring(ax, y):
        for i in xb:
            ax.scatter([x[i]], [y[i]], s=150, facecolor="none", edgecolor=fs.INK, lw=1.0, zorder=4)

    # row 1: lifetime error
    ax = axes[0, j]
    y = np.array([r["life_err_pct"] for r in rows])
    ax.plot(x, y, "o-", color=BLUE, lw=2, ms=6, mec="white", mew=0.6)
    for xi, yi, r in zip(x, y, rows):
        if yi > 10:
            ax.annotate(r["life_worst_step"], (xi, yi), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7.5, color=fs.INK2)
    ring(ax, y)
    ax.axhline(10, color=GREY, lw=0.8, ls=":")
    ax.set_yscale("log")
    # row 2: population error
    ax = axes[1, j]
    y = np.array([r["pop_err"] for r in rows])
    YMAX = 0.1
    ax.plot(x, np.minimum(y, YMAX), "o-", color=BLUE, lw=2, ms=6, mec="white", mew=0.6)
    for xi, yi in zip(x, y):
        if yi > YMAX:
            ax.annotate(f"{yi:.2f} ↑", (xi, YMAX), xytext=(4, -2), textcoords="offset points",
                        fontsize=8, color="#c0392b", va="top")
    ring(ax, y)
    ax.axhline(0.05, color=GREY, lw=0.8, ls=":")
    ax.set_ylim(-0.005, YMAX * 1.05)
    # row 3: map quality
    ax = axes[2, j]
    for k, col, lab, ls in (("oracle_cc", GREY, "difference map, Fo−Fo limit", "--"),
                            ("dmap_cc", BLUE, "difference map, recovered", "-"),
                            ("ext_cc", ORANGE, "extrapolated map, recovered", "-"),
                            ("dark_cc", ORANGE, "dark map alone (baseline)", ":")):
        y = np.array([r[k] for r in rows])
        YMIN = 0.82
        ax.plot(x, np.maximum(y, YMIN), ls, color=col, lw=2 if ls == "-" else 1.3,
                marker="o" if ls == "-" else None, ms=5, mec="white", mew=0.6, label=lab)
        for xi, yi in zip(x, y):
            if yi < YMIN and ls == "-":
                ax.annotate(f"{yi:.2f} ↓", (xi, YMIN), xytext=(4, 2), textcoords="offset points",
                            fontsize=8, color="#c0392b", va="bottom")
        ax.set_ylim(YMIN - 0.005, 1.0)
        if k == "dmap_cc":
            ring(ax, y)
    ax.set_xlabel(xlabel, fontsize=9, color=fs.INK2)
    for i in range(3):
        a = axes[i, j]
        if scale == "log":
            a.set_xscale("log")
            a.set_xticks(x, [f"{v:g}" for v in x])
            a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        elif scale == "rev":
            a.invert_xaxis()
            a.set_xticks(x, [f"{v:g}" for v in x])
        else:
            a.set_xscale("log")
            a.set_xticks(x, [f"{v:.0%}" for v in x])
            a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        fs.clean(a)
    # descriptors along the top
    ax = axes[0, j]
    riso = [r["r_iso_max"] for r in rows]
    fs.title(ax, ["(a) Number of delays", "(b) Activation fraction", "(c) Resolution"][j],
             f"R_iso {min(riso):.3f}–{max(riso):.3f}; σ₆/σ₅ "
             f"{min(r['nonlin'] for r in rows):.2f}–{max(r['nonlin'] for r in rows):.2f}")

axes[0, 0].set_ylabel("worst lifetime error (%)", fontsize=9, color=fs.INK2)
axes[1, 0].set_ylabel("worst population error\n(fraction of molecules)", fontsize=9, color=fs.INK2)
axes[2, 0].set_ylabel("map CC with truth, worst state", fontsize=9, color=fs.INK2)
axes[2, 2].legend(fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.02))
fig.suptitle("TtCarH, perfect data: what the number of delays, activation and resolution do\n"
             "baseline (ringed): 28 delays · 30 % activation · 1.5 Å · cleaned models · starts dark · cofactor mask; "
             "dotted lines: 10 % lifetime error, 0.05 population error; red arrows: off-scale values",
             fontsize=10.5, color=fs.INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(D, "scorecard.png"), dpi=150)
print("wrote", os.path.join(D, "scorecard.png"))
