"""Figure for the crystallography tests (reads results/crystal.json)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rows = json.load(open("results/crystal.json"))
FS = [0.05, 0.1, 0.2, 0.4, 0.8]
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8a85"
act = [r for r in rows if r["which"] == "X_map" and r["noise"] == 0.01 and r["move"] == 1.0]

fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))

# (a) apparent number of states
ax = axes[0]
for key, col, lab, dx in (("amplitude_rank", ORANGE, "Fo−Fo amplitudes (draft's route)", -0.004),
                          ("map_rank", BLUE, "difference maps in a 6 Å mask", 0.004)):
    m = [np.mean([r[key] for r in act if r["f"] == f]) for f in FS]
    ax.plot(FS, m, "o-", color=col, lw=2, label=lab)
ax.axhline(3, color=GREY, lw=1, ls=":")
ax.text(0.05, 3.08, "true: 3 intermediates", fontsize=8, color="0.4")
ax.set_xscale("log")
ax.set_xticks(FS, [str(f) for f in FS])
ax.set_ylim(1.5, 5.5)
ax.set_xlabel("activation fraction f", fontsize=9)
ax.set_ylabel("number of states found (rank)", fontsize=9)
ax.set_title("Amplitudes overcount states at high activation", fontsize=10, loc="left")
ax.legend(fontsize=8, frameon=False, loc="upper left")

# (b) activation recovered
ax = axes[1]
for which, col, lab in (("X_map", BLUE, "noisy Fo−Fo maps"), ("X_map_lin", GREY, "noise-free, first-order")):
    sub = [r for r in rows if r["which"] == which and r["noise"] == 0.01 and r["move"] == 1.0]
    a = [np.mean([r["Constrained kinetic"]["alpha"] for r in sub if r["f"] == f]) for f in FS]
    ax.plot(FS, a, "o", color=col, ms=7 if which == "X_map" else 5, label=lab, zorder=3)
xx = np.array([0.04, 1.0])
ax.plot(xx, xx, color="0.75", lw=1)
ax.plot(xx, xx / 2, color="0.45", lw=1, ls="--")
ax.text(0.5, 0.56, "α = f", fontsize=8, color="0.5", rotation=33)
ax.text(0.5, 0.21, "α = f / 2", fontsize=8, color="0.3", rotation=33)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(FS, [str(f) for f in FS])
ax.set_xlabel("true activation fraction f", fontsize=9)
ax.set_ylabel("recovered α (minimal-α rule)", fontsize=9)
ax.set_title("Recovered α tracks f / 2", fontsize=10, loc="left")
ax.legend(fontsize=8, frameon=False, loc="upper left")

# (c) extrapolated intermediate maps vs truth, per intermediate, against data quality
ax = axes[2]
noisy = [r for r in rows if r["which"] == "X_map" and r["move"] == 1.0]
snr = np.array([r["snr"] for r in noisy])
shades = (0.35, 0.65, 1.0)
for i, op in enumerate(shades):
    cc = np.array([r["Constrained kinetic"]["cc_ext"][i] for r in noisy])
    base = np.mean([r["cc_dark"][i] for r in noisy])
    ax.scatter(snr, cc, color=BLUE, alpha=op, s=26, zorder=3, edgecolor="white", linewidth=0.5,
               label=f"I{i + 1}  (dark map alone: {base:.2f})")
    ax.axhline(base, color=BLUE, alpha=op, lw=1, ls="--")
ax.set_xscale("log")
ax.set_ylim(0.2, 1.02)
ax.set_xlabel("Fo−Fo signal-to-noise (‖ΔF‖ / ‖noise‖)", fontsize=9)
ax.set_ylabel("map CC with true intermediate", fontsize=9)
ax.set_title("Extrapolated maps recover I2, I3 (dashed: dark map)", fontsize=10, loc="left")
ax.legend(fontsize=8, frameon=False, loc="lower right")
from matplotlib.ticker import NullFormatter
for a in axes:
    a.xaxis.set_minor_formatter(NullFormatter())
    a.yaxis.set_minor_formatter(NullFormatter())
axes[2].set_xticks([0.5, 1, 2, 5], ["0.5", "1", "2", "5"])
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(labelsize=8)
    a.grid(color="0.93")
fig.tight_layout()
fig.savefig("figures/crystal.png", dpi=130)
print("ok")
