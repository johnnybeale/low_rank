"""Draft figure for the decision guide (3 days, noise calibrated to the real CarH data; decision_guide*.py).
(a) median lifetime error of the 30-delay series, resolution x occupancy, with the measured R_iso ratio of one delay
(b) median lifetime error vs number of delays at b = 30 %, one line per resolution
(c) map CC with the true state maps at 2.5 A vs occupancy: kinetic series (CKD, 30 delays), 5 snapshots at the
    intermediates' maxima, single snapshot (whole budget at I2)
(d-f) populations of three 30-delay examples, replicate nearest the median lifetime error: recovered (solid), true (dashed)
-> paper/planning/drafts/fig_decision_guide.pdf/.png and Prism tables paper/planning/drafts/csv/prism_dg_*.csv
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm, LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decision_guide as dg  # noqa: E402
import decision_guide_summary as dgs  # noqa: E402  (writes summary.csv; provides score, tf)

OUT, CSV = "paper/planning/drafts", "paper/planning/drafts/csv"
INK, MUTED, GRID = "#0b0b0b", "#5f5f5a", "#e1e0d9"
BLUE = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
RES_C = {1.5: "#86b6ef", 2.0: "#3987e5", 2.5: "#1c5cab", 3.0: "#0d366b"}       # ordinal ramp
STRAT = [("cc_series_n30", "kinetic series (30 delays)", "#eb6834", "o"),
         ("cc_snapshot", "5 snapshots", "#1baf7a", "s"),
         ("I2_single", "1 snapshot (I2 only)", "#eda100", "D")]
SC = ["#8a8a85", "#2a78d6", "#eb6834", "#1baf7a", "#c98500", "#d55181"]
ST = ["dark", "I1", "I2", "I3", "I4", "I5"]
EX = [(1.5, 0.30, "works: 1.5 Å, b = 30 %"), (2.5, 0.30, "borderline: 2.5 Å, b = 30 % (CarH test)"),
      (2.5, 0.10, "fails: 2.5 Å, b = 10 %")]

S = pd.read_csv(f"{dg.OUT}/summary.csv")
M = pd.read_csv(f"{dg.OUT}/maps_summary.csv")
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED})
fig = plt.figure(figsize=(9.6, 7.6), constrained_layout=True)
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
ax_e = [fig.add_subplot(gs[1, i]) for i in range(3)]


def clean(a):
    a.spines[["top", "right"]].set_visible(False)


# (a) heat map
H = S[S.delays == 30].pivot(index="b", columns="d", values="median_err").sort_index(ascending=False)
R = S[S.delays == 10].pivot(index="b", columns="d", values="ratio").sort_index(ascending=False)
im = ax_a.imshow(H.values.clip(1, 1e3), cmap=BLUE, norm=LogNorm(1, 1e3), aspect="auto")
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v = H.values[i, j]
        txt = "fail" if v >= 1e3 else f"{v:.0f} %" if v >= 10 else f"{v:.1f} %"
        col = "white" if v > 25 else INK
        ax_a.text(j, i - 0.12, txt, ha="center", va="center", color=col, fontsize=8, fontweight="bold")
        ax_a.text(j, i + 0.22, f"ratio {R.values[i, j]:.2f}", ha="center", va="center", color=col, fontsize=6.5)
ax_a.set_xticks(range(H.shape[1]), [f"{d:.1f}" for d in H.columns])
ax_a.set_yticks(range(H.shape[0]), [f"{100 * b:.0f}" for b in H.index])
ax_a.set_xlabel("resolution (Å)")
ax_a.set_ylabel("occupancy b (%)")
ax_a.tick_params(length=0)
for s in ax_a.spines.values():
    s.set_visible(False)
ax_a.set_title("(a) lifetime error, 30 delays\nratio = R$_{iso}$ light–dark / noise, 10-delay split", loc="left", fontsize=8)

# (b) number of delays at b = 30 %
for d in dg.RES:
    g = S[(S.d == d) & (S.b == 0.30)].sort_values("delays")
    ax_b.semilogy(g.delays, g.median_err, "-o", color=RES_C[d], lw=2, ms=6, mec="white", mew=1)
    ax_b.text(30.8, g.median_err.iloc[-1], f"{d:.1f} Å", color=INK, va="center", fontsize=7.5)
ax_b.axhline(10, color=MUTED, ls=":", lw=1)
ax_b.set_xticks(dg.NS)
ax_b.set_yticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"])
ax_b.minorticks_off()
ax_b.set_xlim(8, 34)
ax_b.set_xlabel("number of delays (same 3 days)")
ax_b.set_ylabel("median lifetime error (%)")
ax_b.grid(axis="y", color=GRID, lw=0.6)
ax_b.set_title("(b) splitting the beamtime, b = 30 %", loc="left", fontsize=8)
clean(ax_b)

# (c) map quality at 2.5 A
g = M[M.d == 2.5].sort_values("b")
for col, lab, c, mk in STRAT:
    ax_c.plot(100 * g.b, g[col], "-", marker=mk, color=c, lw=2, ms=6, mec="white", mew=1, label=lab)
ax_c.set_ylim(0, 1)
ax_c.set_xticks([5, 10, 20, 30])
ax_c.set_xlabel("occupancy b (%)")
ax_c.set_ylabel("map CC with true state")
ax_c.grid(axis="y", color=GRID, lw=0.6)
ax_c.legend(frameon=False, fontsize=7, loc="lower right")
ax_c.set_title("(c) state maps at 2.5 Å, same 3 days", loc="left", fontsize=8)
clean(ax_c)

# (d-f) examples
tf = dgs.tf
for a, (d, b, lab), letter in zip(ax_e, EX, "def"):
    fs = sorted(glob.glob(f"{dg.OUT}/{dg.tag(d, b, 30)}/*.npz"))
    zs = [np.load(f, allow_pickle=True) for f in fs]
    es = np.array([dgs.score(z)[0] for z in zs])
    z = zs[int(np.argmin(np.abs(es - np.median(es))))]
    from scipy.linalg import expm
    kt = 1 / z["tau_true"]
    Kt = np.zeros((6, 6))
    for j in range(5):
        Kt[j + 1, j], Kt[j, j] = kt[j], -kt[j]
    P = np.array([expm(z["K"] * x)[:, 0] for x in tf]).T
    Pt = np.array([expm(Kt * x)[:, 0] for x in tf]).T
    for j in range(6):
        a.semilogx(tf, Pt[j], "--", color=INK, lw=0.8)
        a.semilogx(tf, P[j], "-", color=SC[j], lw=1.6, label=ST[j])
    a.plot(z["t"], np.full_like(z["t"], -0.05), "|", color=MUTED, ms=4)
    a.set_ylim(-0.08, 1.05)
    a.set_xlabel("time (s)")
    e = es[int(np.argmin(np.abs(es - np.median(es))))]
    a.set_title(f"({letter}) {lab}\nlifetime error: median {np.median(es):.0f} %, shown {e:.0f} %", loc="left", fontsize=8)
    clean(a)
    pd.DataFrame(dict(delay_s=tf, **{f"{s}_true": Pt[j] for j, s in enumerate(ST)},
                      **{f"{s}_recovered": P[j] for j, s in enumerate(ST)})).to_csv(
        f"{CSV}/prism_dg_example_{dg.tag(d, b, 30)}.csv", index=False, float_format="%.5g")
ax_e[0].set_ylabel("population")
ax_e[0].plot([], [], "--", color=INK, lw=0.8, label="truth")
fig.legend(*ax_e[0].get_legend_handles_labels(), loc="outside lower center", ncol=7, frameon=False, fontsize=7.5)
fig.suptitle("Decision guide: 3 days at 36k indexed patterns/h, noise calibrated to the CarH test data (qFo–Fo, 10 replicates)",
             x=0.01, ha="left", fontsize=9)
fig.savefig(f"{OUT}/fig_decision_guide.pdf")
fig.savefig(f"{OUT}/fig_decision_guide.png", dpi=150)

# Prism tables
H.to_csv(f"{CSV}/prism_dg_a_lifetime_error_n30.csv", float_format="%.4g")
R.to_csv(f"{CSV}/prism_dg_a_ratio_n10.csv", float_format="%.4g")
S[S.b == 0.30].pivot(index="delays", columns="d", values="median_err").to_csv(f"{CSV}/prism_dg_b_delays_b30.csv", float_format="%.4g")
M[M.d == 2.5][["b"] + [c for c, *_ in STRAT]].to_csv(f"{CSV}/prism_dg_c_mapcc_2.5A.csv", index=False, float_format="%.4g")
print("written")
