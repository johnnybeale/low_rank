"""Draft figure for the decision guide (3 days, noise calibrated to the real CarH data; decision_guide*.py).
(a) the three beamtime options: 2.6 M patterns, half dark (pooled), the light half split over 10, 20 or 30 delays,
    and where the delays fall on the CarH time course
(b-d) median lifetime error (10 replicates), resolution x occupancy, for 10, 20 and 30 delays; each cell also gives
    the measured R_iso ratio (light-dark / noise) at one delay of that split
Separate draft: snapshot strategies vs kinetic series at 2.5 A (fig_decision_snapshots).
-> paper/planning/drafts/fig_decision_guide.pdf/.png, fig_decision_snapshots.pdf/.png,
   Prism tables paper/planning/drafts/csv/prism_dg_*.csv
"""
import os
import sys

os.environ.setdefault("F_ACT", "0.3")
os.environ.setdefault("DARK_START", "1")
os.environ.setdefault("STATE_SET", "states_clean")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "pdb_modelling"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

import decision_guide as dg  # noqa: E402
import populations as pop  # noqa: E402

OUT, CSV = "paper/planning/drafts", "paper/planning/drafts/csv"
INK, MUTED, GRID, DARK_C, LIGHT_C = "#0b0b0b", "#5f5f5a", "#e1e0d9", "#8a8a85", "#eb6834"
BLUE = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
SC = ["#8a8a85", "#2a78d6", "#eb6834", "#1baf7a", "#c98500", "#d55181"]
ST = ["dark", "I1", "I2", "I3", "I4", "I5"]
STRAT = [("cc_series_n30", "kinetic series (30 delays)", "#eb6834", "o"),
         ("cc_snapshot", "5 snapshots", "#1baf7a", "s"),
         ("I2_single", "1 snapshot (I2 only)", "#eda100", "D")]

S = pd.read_csv(f"{dg.OUT}/summary.csv")
M = pd.read_csv(f"{dg.OUT}/maps_summary.csv")
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED})

fig = plt.figure(figsize=(9.6, 6.6), constrained_layout=True)
gs = fig.add_gridspec(2, 3, height_ratios=[0.8, 1])
ga = gs[0, :].subgridspec(4, 2, width_ratios=[1, 1.6], height_ratios=[0.9, 1, 1, 1], hspace=0.08, wspace=0.08)

# (a) left: how the patterns are split
NP = dg.TOTAL
for i, n in enumerate(dg.NS):
    a = fig.add_subplot(ga[i + 1, 0])
    a.barh(0, NP / 2 / 1e6, height=0.6, color=DARK_C, edgecolor="white", lw=1)
    w = NP / 2 / n / 1e6
    a.barh(np.zeros(n), np.full(n, w), left=NP / 2 / 1e6 + w * np.arange(n), height=0.6, color=LIGHT_C,
           edgecolor="white", lw=0.8 if n <= 20 else 0.5)
    a.text(NP / 4 / 1e6, 0, "dark 1.3 M", ha="center", va="center", color="white", fontsize=7)
    a.text(-0.05, 0, f"{n} delays", ha="right", va="center", color=INK, fontsize=8)
    a.text(NP / 1e6 + 0.05, 0, f"{NP / 2 / n / 1e3:.0f}k / delay", ha="left", va="center", color=MUTED, fontsize=7)
    a.set_xlim(0, NP / 1e6)
    a.set_ylim(-0.5, 0.5)
    a.axis("off")
    if i == 0:
        a.text(0, 1.0, "(a) 3 days × 36k indexed patterns/h = 2.6 M patterns", transform=a.transAxes,
               ha="left", va="bottom", fontsize=8)

# (a) right: where the delays fall on the CarH time course
tf = np.logspace(-10, -1, 400)
P = pop.activated(tf)
top = fig.add_subplot(ga[0, 1])
for j in range(6):
    top.semilogx(tf, P[j], color=SC[j], lw=1.2)
    k = int(np.argmax(P[j])) if j else 0
    top.text(tf[k], P[j, k] + 0.08, ST[j], color=INK, fontsize=6.5, ha="center" if j else "left")
top.set_xlim(tf[0] / 1.5, tf[-1] * 1.5)
top.set_ylim(0, 1.35)
top.axis("off")
rows = []
for i, n in enumerate(dg.NS):
    a = fig.add_subplot(ga[i + 1, 1], sharex=top)
    t = np.logspace(-10, -1, n)
    a.vlines(t, -0.35, 0.35, color=LIGHT_C, lw=1.2)
    a.set_ylim(-0.5, 0.5)
    a.set_yticks([])
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    if i < 2:
        a.tick_params(axis="x", which="both", labelbottom=False, length=0)
        a.spines["bottom"].set_visible(False)
    else:
        a.set_xlabel("time (s)")
    rows += [dict(delays=n, delay_s=x) for x in t]

# (b-d) heat maps, one per number of delays, shared colour scale
norm = LogNorm(1, 1e3)
axh = [fig.add_subplot(gs[1, i]) for i in range(3)]
for a, n, letter in zip(axh, dg.NS, "bcd"):
    g = S[S.delays == n]
    H = g.pivot(index="b", columns="d", values="median_err").sort_index(ascending=False)
    R = g.pivot(index="b", columns="d", values="ratio").sort_index(ascending=False)
    im = a.imshow(H.values.clip(1, 1e3), cmap=BLUE, norm=norm, aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            v = H.values[i, j]
            txt = "fail" if v >= 1e3 else f"{v:.0f} %" if v >= 10 else f"{v:.1f} %"
            col = "white" if v > 25 else INK
            a.text(j, i - 0.13, txt, ha="center", va="center", color=col, fontsize=8, fontweight="bold")
            a.text(j, i + 0.23, f"{R.values[i, j]:.2f}", ha="center", va="center", color=col, fontsize=6.5)
    a.set_xticks(range(H.shape[1]), [f"{d:.1f}" for d in H.columns])
    a.set_yticks(range(H.shape[0]), [f"{100 * b:.0f}" for b in H.index])
    a.set_xlabel("resolution (Å)")
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_title(f"({letter}) {n} delays × {dg.TOTAL / 2 / n / 1e3:.0f}k patterns", loc="left", fontsize=8)
    H.to_csv(f"{CSV}/prism_dg_lifetime_error_n{n}.csv", float_format="%.4g")
    R.to_csv(f"{CSV}/prism_dg_ratio_n{n}.csv", float_format="%.4g")
axh[0].set_ylabel("occupancy b (%)")
cb = fig.colorbar(im, ax=axh, shrink=0.85, pad=0.01)
cb.set_label("median lifetime error (%)\n(small number: R$_{iso}$ ratio)", fontsize=7.5)
cb.set_ticks([1, 10, 100, 1000], labels=["1", "10", "100", "≥1000"])
cb.outline.set_visible(False)
fig.suptitle("Decision guide: 3 days of beamtime, noise calibrated to the CarH test data (qFo–Fo, 10 replicates)",
             x=0.01, ha="left", fontsize=9)
fig.savefig(f"{OUT}/fig_decision_guide.pdf")
fig.savefig(f"{OUT}/fig_decision_guide.png", dpi=150)
pd.DataFrame(rows).to_csv(f"{CSV}/prism_dg_a_delays.csv", index=False, float_format="%.4g")
pd.DataFrame(dict(delay_s=tf, **{s: P[j] for j, s in enumerate(ST)})).to_csv(
    f"{CSV}/prism_dg_a_populations.csv", index=False, float_format="%.5g")

# separate draft: map quality, snapshots vs series at 2.5 A
f2, ax = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
g = M[M.d == 2.5].sort_values("b")
for col, lab, c, mk in STRAT:
    ax.plot(100 * g.b, g[col], "-", marker=mk, color=c, lw=2, ms=6, mec="white", mew=1, label=lab)
ax.set_ylim(0, 1)
ax.set_xticks([5, 10, 20, 30])
ax.set_xlabel("occupancy b (%)")
ax.set_ylabel("map CC with true state")
ax.grid(axis="y", color=GRID, lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=7, loc="lower right")
ax.set_title("State maps at 2.5 Å, same 3 days", loc="left", fontsize=8)
f2.savefig(f"{OUT}/fig_decision_snapshots.pdf")
f2.savefig(f"{OUT}/fig_decision_snapshots.png", dpi=150)
M[M.d == 2.5][["b"] + [c for c, *_ in STRAT]].to_csv(f"{CSV}/prism_dg_snapshots_mapcc_2.5A.csv", index=False,
                                                       float_format="%.4g")
print("written")
