"""Analysis figure for one TtCarH run (reads OUT/analysis_{cofactor,protein}.json).

(a) singular values: how many states the data show
(b) populations: ground truth (lines) and recovered (dots)
(c) lifetimes: recovered vs true, per step
(d) extrapolated intermediate maps: CC with truth, vs the dark map alone

Run:  [F_ACT=.. DARK_START=.. STATE_SET=..] ../.venv/bin/python plot_analysis.py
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
import populations as pop  # noqa: E402

res = {}
for m in ("cofactor", "protein"):
    res.update(json.load(open(os.path.join(pop.OUT, f"analysis_{m}.json"))))
c, p = res["cofactor"], res["protein"]
inter = pop.STATES[1:]

fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))

# (a) singular values
ax = axes[0, 0]
series = (("Fo-Fo maps", "Fo−Fo maps (what the method uses)", "#2a78d6", "-", 2.2),
          ("Fo-Fo amplitudes", "Fo−Fo amplitudes", "#eb6834", "-", 1.6),
          ("true complex differences", "true complex differences (not observable)", "#222222", ":", 1.4))
for key, lab, col, ls, lw in series:
    v = np.array(c["singular_values"][key])[:12]
    ax.plot(np.arange(1, len(v) + 1), v, ls, color=col, lw=lw, marker="o", ms=4, mec="white", mew=0.5, label=lab)
ax.axvspan(0.5, 5.5, color="#2a78d6", alpha=0.06, lw=0)
v = np.array(c["singular_values"]["Fo-Fo maps"])
ax.annotate(f"gap after 5 states\n{v[4]:.3f} → {v[5]:.3f}", (5.5, v[5]), xytext=(7.2, 3e-2),
            fontsize=8, color=fs.INK2, arrowprops=dict(arrowstyle="-", color="#9a9a95", lw=0.8))
ax.text(3, 2.2, "5 intermediates", ha="center", fontsize=8.5, color="#2a78d6")
ax.set_yscale("log")
ax.set_ylim(1e-7, 4)
ax.set_xlim(0.5, 12.5)
ax.set_xticks(range(1, 13))
ax.set_xlabel("component", fontsize=9, color=fs.INK2)
ax.set_ylabel("singular value / first", fontsize=9, color=fs.INK2)
fs.title(ax, "(a) The data show five states", "nonlinearity of |F| leaves the tail above the noise-free floor")
ax.legend(fontsize=8, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.3))
fs.clean(ax)

# (b) populations, truth vs recovered
ax = axes[0, 1]
t = pop.DELAYS
tf = np.logspace(np.log10(t[0]) - 0.3, np.log10(t[-1]) + 0.3, 500)
kin = c.get("kin_states", inter)
Pt = pop.activated(tf)
Pf = np.array(c.get("P_found_all", c["P_found"]))
for i, n in enumerate(kin):
    ax.plot(tf, Pt[i], color=fs.COLOR[n], lw=1.6, alpha=0.55)
    ax.plot(t, Pf[i], "o", color=fs.COLOR[n], ms=5, mec="white", mew=0.6, zorder=3)
fs.peak_labels(ax, tf, Pt, kin, ["dark" if n == "dark*" else n for n in kin])
ax.set_xscale("log")
fs.time_axis(ax)
ax.set_xlim(tf[0], tf[-1])
ax.set_ylim(-0.03, 1.12)
ax.set_xlabel("delay", fontsize=9, color=fs.INK2)
ax.set_ylabel("fraction of activated molecules", fontsize=9, color=fs.INK2)
fs.title(ax, "(b) Populations recovered from the maps",
         f"lines: ground truth · dots: recovered (cofactor mask); cosine with truth {c['cos_P']:.4f}")
fs.clean(ax)

# (c) lifetimes, recovered vs true
ax = axes[1, 0]
tt = np.array(sorted(c["lifetimes_true"]))
steps = (["dark → I1"] if pop.DARK_START else []) + [f"I{i} → I{i + 1}" for i in range(1, 5)]
y = np.arange(len(tt))[::-1]
for mask, r, dy, mk in (("cofactor", c, 0.12, "o"), ("protein", p, -0.12, "D")):
    tfnd = np.array(sorted(r["lifetimes_found"]))
    ax.scatter(tfnd, y + dy, marker=mk, s=40, color="#2a78d6" if mask == "cofactor" else "#86b6ef",
               zorder=3, label=f"recovered, {mask} mask", edgecolor="white", linewidth=0.5)
for yi, true, fc in zip(y, tt, sorted(c["lifetimes_found"])):
    ax.plot([true, true], [yi - 0.3, yi + 0.3], color=fs.INK, lw=1.6)
    err = round(100 * (fc - true) / true) + 0  # +0 avoids "-0"
    ax.text(1.02, yi, f"{fs.fmt_time(true)}   {err:+.0f}%", transform=ax.get_yaxis_transform(),
            fontsize=8.5, va="center", color="#c0392b" if abs(err) > 10 else fs.INK2)
ax.plot([], [], color=fs.INK, lw=1.6, label="true lifetime")
ax.set_xscale("log")
fs.time_axis(ax)
ax.set_xlim(tt.min() / 4, tt.max() * 4)
ax.set_yticks(y, steps, fontsize=9)
ax.set_ylim(-0.7, len(tt) - 0.3)
ax.set_xlabel("lifetime", fontsize=9, color=fs.INK2)
fs.title(ax, "(c) Lifetimes recovered", "right: true lifetime and error of the cofactor-mask estimate")
ax.legend(fontsize=8, frameon=False, loc="upper right")
fs.clean(ax)
ax.grid(axis="y", visible=False)

# (d) extrapolated maps vs truth: dumbbell from dark-map baseline to recovered
ax = axes[1, 1]
x = np.arange(len(inter))
for r, dx, col, lab in ((c, -0.15, "#2a78d6", f"cofactor mask ({c['voxels'] // 1000}k voxels)"),
                        (p, 0.15, "#86b6ef", f"protein mask ({p['voxels'] // 1000}k voxels)")):
    for i in x:
        ax.plot([i + dx, i + dx], [r["cc_dark"][i], r["cc_ext"][i]], color=col, lw=2, zorder=2)
    ax.scatter(x + dx, r["cc_dark"], s=34, color="white", edgecolor=col, linewidth=1.5, zorder=3)
    ax.scatter(x + dx, r["cc_ext"], s=40, color=col, zorder=3, label=lab)
for i in x:
    ax.text(i - 0.15, c["cc_ext"][i] + 0.006, f"{c['cc_ext'][i]:.2f}", ha="center", fontsize=7.5, color=fs.INK2)
ax.scatter([], [], s=34, color="white", edgecolor=fs.INK2, linewidth=1.5, label="dark map alone")
ax.set_xticks(x, [f"{s}\n{pop.PDB[s]}" for s in inter], fontsize=8.5)
lo = min(min(c["cc_dark"]), min(p["cc_dark"]))
ax.set_ylim(np.floor(lo * 20) / 20 - 0.02, 1.01)
ax.set_ylabel("map CC with true intermediate", fontsize=9, color=fs.INK2)
fs.title(ax, "(d) Extrapolated intermediate maps",
         f"open: dark map alone → filled: recovered (ρ_dark + Δρ/α̂, α̂/f = {c['alpha_over_f']:.2f})")
ax.legend(fontsize=8, frameon=False, loc="lower left")
fs.clean(ax)
ax.grid(axis="x", visible=False)

desc = (f"{len(pop.DELAYS)} delays · 1.5 Å · no measurement errors · activation {pop.F_ACT:.0%}"
        + (" · cleaned models" if pop.STATE_SET == "states_clean" else " · deposited models")
        + (" · starts dark" if pop.DARK_START else " · starts in I1")
        + f" · difference-map error {100 * c['err_A']:.0f}%")
fig.suptitle("TtCarH simulated Fo−Fo series: constrained kinetic resolution\n" + desc,
             fontsize=11, color=fs.INK, x=0.01, y=0.995, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=2.5, w_pad=3)
fig.savefig(os.path.join(pop.OUT, "analysis.png"), dpi=150)
print("wrote", os.path.join(pop.OUT, "analysis.png"))
