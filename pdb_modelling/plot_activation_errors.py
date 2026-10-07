"""Activation fraction: perfect data vs data with realistic errors (PDB-median crystal, 1.5 A).

Reads sweeps/activation.json and sweeps/activation_noisy.json.
Run:  ../.venv/bin/python plot_activation_errors.py  -> sweeps/activation_errors.png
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
perfect = sorted(json.load(open(os.path.join(D, "activation.json"))), key=lambda r: r["f"])
noisy = sorted(json.load(open(os.path.join(D, "activation_noisy.json"))), key=lambda r: r["f"])
GREY, BLUE, ORANGE = "#8a8a85", "#2a78d6", "#eb6834"

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
x_p = np.array([r["f"] for r in perfect])
x_n = np.array([r["f"] for r in noisy])

ax = axes[0]
ax.plot(x_p, [r["life_err_pct"] for r in perfect], "o--", color=GREY, lw=1.6, ms=5, label="perfect data")
ax.plot(x_n, [r["life_err_pct"] for r in noisy], "o-", color=BLUE, lw=2.2, ms=6, mec="white", label="realistic errors")
for r in noisy:
    ax.annotate(r["life_worst_step"], (r["f"], r["life_err_pct"]), xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=7, color=fs.INK2)
ax.axhline(10, color="#9a9a95", lw=0.8, ls=":")
ax.set_yscale("log")
ax.set_ylabel("worst lifetime error (%)", fontsize=9, color=fs.INK2)
fs.title(ax, "(a) Kinetics: lifetimes", "worst step labelled; dotted: 10 %")

ax = axes[1]
ax.plot(x_p, [r["pop_err"] for r in perfect], "o--", color=GREY, lw=1.6, ms=5, label="perfect data")
ax.plot(x_n, [r["pop_err"] for r in noisy], "o-", color=BLUE, lw=2.2, ms=6, mec="white", label="realistic errors")
ax.axhline(0.05, color="#9a9a95", lw=0.8, ls=":")
ax.set_ylabel("worst population error (fraction of molecules)", fontsize=9, color=fs.INK2)
fs.title(ax, "(b) Kinetics: populations", "dotted: 0.05")
ax.legend(fontsize=8, frameon=False, loc="upper center")

ax = axes[2]
ax.plot(x_p, [r["dmap_cc"] for r in perfect], "o--", color=GREY, lw=1.6, ms=5, label="difference map, perfect data")
ax.plot(x_n, [r["oracle_cc"] for r in noisy], ":", color=BLUE, lw=1.4, label="difference map, Fo−Fo limit (errors)")
ax.plot(x_n, [r["dmap_cc"] for r in noisy], "o-", color=BLUE, lw=2.2, ms=6, mec="white",
        label="difference map, recovered (errors)")
ax.plot(x_n, [r["ext_cc"] for r in noisy], "s-", color=ORANGE, lw=2, ms=5, mec="white",
        label="extrapolated map, recovered (errors)")
ax.plot(x_n, [r["dark_cc"] for r in noisy], ":", color=ORANGE, lw=1.2, label="dark map alone")
for r in noisy:
    ax.annotate(f"S/N {r['snr_dF']:.2f}", (r["f"], r["dmap_cc"]), xytext=(0, -13), textcoords="offset points",
                ha="center", fontsize=7, color=BLUE)
ax.set_ylabel("map CC with truth, worst state", fontsize=9, color=fs.INK2)
fs.title(ax, "(c) Structures", "S/N: ‖ΔF_true‖ / ‖ΔF_obs − ΔF_true‖ of the Fo−Fo data")
ax.legend(fontsize=7.5, frameon=False, loc="lower right")

for a in axes:
    a.set_xscale("log")
    a.set_xticks(x_n, [f"{v:.0%}" for v in x_n])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel("activation fraction", fontsize=9, color=fs.INK2)
    fs.clean(a)
r0 = noisy[0]
fig.suptitle("Activation fraction with and without measurement errors — TtCarH, 28 delays, 1.5 Å, one replicate\n"
             f"errors: PDB-median crystal at 1.5 Å (mean B {r0['B_mean']:.0f} Å², ⟨I/σ⟩ overall 17, outer shell 2.9); "
             "dark measured once and shared; French–Wilson amplitudes",
             fontsize=10, color=fs.INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(os.path.join(D, "activation_errors.png"), dpi=150)
print("wrote", os.path.join(D, "activation_errors.png"))
