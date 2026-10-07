"""Scorecard with realistic errors: 10 replicates per point, vs perfect data.

Columns: number of delays | activation | resolution.
Rows: worst lifetime error | worst population error | map quality (worst state).
Blue: median of the replicates, band = interquartile range, thin lines = min/max.
Grey dashed: perfect data.  Reads sweeps/<sweep>.json and sweeps/<sweep>_noisy.json.

Run:  ../.venv/bin/python plot_noisy_sweeps.py -> sweeps/scorecard_noisy.png, sweeps/scorecard_noisy_summary.csv
"""
import csv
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
        ("resolution", "dmin", "resolution of the crystal (Å)", "rev", 1.5)]
ROWS = [("life_err_pct", "worst lifetime error (%)", True, 10),
        ("pop_err", "worst population error\n(fraction of molecules)", False, 0.05),
        ("maps", "map CC with truth, worst state", False, None)]
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8a85"


def stats(rows, key, xkey):
    xs = sorted({r[xkey] for r in rows})
    out = {}
    for x in xs:
        v = np.array([r[key] for r in rows if r[xkey] == x], float)
        out[x] = (np.median(v), np.percentile(v, 25), np.percentile(v, 75), v.min(), v.max(), len(v))
    return xs, out


summary = []
fig, axes = plt.subplots(3, 3, figsize=(14.5, 11), sharey="row")
for j, (name, xkey, xlabel, scale, base) in enumerate(COLS):
    perfect = json.load(open(os.path.join(D, f"{name}.json")))
    noisy = json.load(open(os.path.join(D, f"{name}_noisy.json")))
    for i, (key, ylabel, logy, ref) in enumerate(ROWS):
        ax = axes[i, j]
        keys = [("dmap_cc", BLUE, "difference map"), ("ext_cc", ORANGE, "extrapolated map")] if key == "maps" \
            else [(key, BLUE, None)]
        for k, col, lab in keys:
            xs, st = stats(noisy, k, xkey)
            med = np.array([st[x][0] for x in xs])
            ax.fill_between(xs, [st[x][1] for x in xs], [st[x][2] for x in xs], color=col, alpha=0.18, lw=0)
            ax.plot(xs, [st[x][3] for x in xs], color=col, lw=0.6, alpha=0.6)
            ax.plot(xs, [st[x][4] for x in xs], color=col, lw=0.6, alpha=0.6)
            ax.plot(xs, med, "o-", color=col, lw=2.2, ms=5, mec="white", mew=0.6,
                    label=f"{lab}, with errors (median, IQR, range)" if lab else "with errors: median, IQR, range")
            pxs = sorted({r[xkey] for r in perfect})
            pv = [np.median([r[k] for r in perfect if r[xkey] == x]) for x in pxs]
            ax.plot(pxs, pv, "--", color=GREY if lab is None or col == BLUE else "#c9a27e", lw=1.4,
                    label=f"{lab}, perfect data" if lab else "perfect data")
            if key == "maps" and col == ORANGE:
                xs2, st2 = stats(noisy, "dark_cc", xkey)
                ax.plot(xs2, [st2[x][0] for x in xs2], ":", color=ORANGE, lw=1.2, label="dark map alone")
            for x in xs:
                summary.append(dict(sweep=name, x=x, metric=k, median=st[x][0], q1=st[x][1], q3=st[x][2],
                                    min=st[x][3], max=st[x][4], n=st[x][5]))
        if ref is not None:
            ax.axhline(ref, color="#9a9a95", lw=0.8, ls=":")
        if logy:
            ax.set_yscale("log")
        if key == "pop_err":
            ax.set_ylim(-0.01, 0.4)
        if key == "maps":
            ax.set_ylim(0, 1)
            ax.set_xlabel(xlabel, fontsize=9, color=fs.INK2)
        if j == 0:
            ax.set_ylabel(ylabel, fontsize=9, color=fs.INK2)
        if scale == "log":
            ax.set_xscale("log")
            ax.set_xticks(xs, [f"{v:g}" for v in xs])
        elif scale == "logpct":
            ax.set_xscale("log")
            ax.set_xticks(xs, [f"{v:.0%}" for v in xs])
        else:
            ax.invert_xaxis()
            ax.set_xticks(xs, [f"{v:g}" for v in xs])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for xb in [base]:
            ax.axvline(xb, color="#cfcfca", lw=0.8)
        fs.clean(ax)
    snr = stats(noisy, "snr_dF", xkey)[1]
    fs.title(axes[0, j], ["(a) Number of delays", "(b) Activation fraction", "(c) Resolution"][j],
             "Fo−Fo S/N " + ", ".join(f"{snr[x][0]:.2f}" for x in sorted(snr)[:: max(1, len(snr) // 4)]) + " …")
axes[0, 1].legend(fontsize=8, frameon=False, loc="upper right")
axes[2, 2].legend(fontsize=7.5, frameon=False, loc="lower left")
fig.suptitle("TtCarH with realistic measurement errors: 10 replicates per point\n"
             "baseline (vertical line): 28 delays · 30 % activation · 1.5 Å · PDB-median crystal (B and ⟨I/σ⟩) · "
             "cleaned models · starts dark · cofactor mask; dotted: 10 % lifetime error, 0.05 population error",
             fontsize=10.5, color=fs.INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(D, "scorecard_noisy.png"), dpi=150)
with open(os.path.join(D, "scorecard_noisy_summary.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)
print("wrote scorecard_noisy.png and scorecard_noisy_summary.csv")
