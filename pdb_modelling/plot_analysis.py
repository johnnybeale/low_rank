"""Figure for the TtCarH error-free test (reads analysis.json)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import populations as pop  # noqa: E402

res = {}
for m in ("cofactor", "protein"):
    res.update(json.load(open(os.path.join(pop.OUT, f"analysis_{m}.json"))))
COLS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
GREY = "#8a8a85"
c = res["cofactor"]

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), gridspec_kw=dict(width_ratios=[1, 1.25, 1]))

# (a) singular values: how many components does each data representation show?
ax = axes[0]
for k, col, ls in (("Fo-Fo amplitudes", "#eb6834", "-"), ("Fo-Fo maps", "#2a78d6", "-"),
                   ("first-order maps", GREY, "--"), ("true complex differences", "0.2", ":")):
    v = np.array(c["singular_values"][k])[:12]
    ax.plot(np.arange(1, len(v) + 1), v, ls, color=col, lw=2 if ls == "-" else 1.2, marker="o", ms=3.5, label=k)
ax.axvline(5.5, color="0.8", lw=1)
ax.text(5.65, 1e-4, "5 intermediates", fontsize=8, color="0.45", rotation=90, va="center")
ax.set_yscale("log")
ax.set_ylim(1e-7, 1.5)
ax.set_xlabel("component", fontsize=9)
ax.set_ylabel("singular value / first", fontsize=9)
ax.set_title("How many states do the data show?", fontsize=10, loc="left")
ax.legend(fontsize=7.5, frameon=False, loc="lower left")

# (b) populations: truth vs recovered
ax = axes[1]
t = pop.DELAYS
tf = np.logspace(np.log10(t[0]) - 0.3, -0.7, 300)
kin = c.get("kin_states", pop.STATES[1:])
Pt = pop.activated(tf)
Pf = np.array(c.get("P_found_all", c["P_found"]))
kcol = {"dark*": GREY, **{s: COLS[i] for i, s in enumerate(pop.STATES[1:])}}
for i, s in enumerate(kin):
    ax.plot(tf, Pt[i], color=kcol[s], lw=1.5, alpha=0.6)
    lab = "dark" if s == "dark*" else f"{s} ({pop.PDB[s]})"
    ax.plot(t, Pf[i], "o", color=kcol[s], ms=4.5, label=lab)
ax.set_xscale("log")
ax.set_ylim(-0.05, 1.1)
ax.set_xlabel("delay (s)", fontsize=9)
ax.set_ylabel("fraction of activated molecules", fontsize=9)
tt, tfnd = np.array(c["lifetimes_true"]), np.array(c["lifetimes_found"])
fmt = lambda x: f"{x * 1e9:.3g} ns" if x < 1e-6 else f"{x * 1e6:.3g} µs" if x < 1e-3 else f"{x * 1e3:.3g} ms"
ax.set_xlabel("delay (s)\nlifetimes found (true): " + ", ".join(f"{fmt(a)} ({fmt(b)})" for a, b in zip(tfnd, tt)),
              fontsize=8.5)
ax.set_title("Populations: truth (lines) and recovered (dots)", fontsize=10, loc="left")
ax.legend(fontsize=7.5, frameon=False, loc="center right")

# (c) extrapolated intermediate maps vs truth
ax = axes[2]
x = np.arange(5)
for j, (mask, dx, a) in enumerate((("cofactor", -0.2, 1.0), ("protein", 0.2, 0.55))):
    r = res[mask]
    ax.bar(x + dx, r["cc_ext"], width=0.36, color="#2a78d6", alpha=a,
           label=f"recovered, {mask} mask ({r['voxels'] // 1000}k voxels)")
    ax.scatter(x + dx, r["cc_dark"], marker="_", s=180, color="0.2", zorder=3,
               label="dark map alone" if j == 0 else None)
ax.set_xticks(x, [f"{s}\n{pop.PDB[s]}" for s in pop.STATES[1:]], fontsize=8)
ax.set_ylim(0.75, 1.0)
ax.set_ylabel("map CC with true intermediate", fontsize=9)
ax.set_title(f"Extrapolated maps (α/f = {c['alpha_over_f']:.2f})", fontsize=10, loc="left")
ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

for a in axes:
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(labelsize=8)
fig.suptitle(f"TtCarH, simulated Fo−Fo series: {len(pop.DELAYS)} delays, 1.5 Å, no errors, activation {pop.F_ACT}"
             + (", cleaned models" if pop.STATE_SET == "states_clean" else "")
             + (", starts dark" if pop.DARK_START else ""),
             fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(pop.OUT, "analysis.png"), dpi=130)
print("ok")
