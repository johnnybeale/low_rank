"""Draft Fig. 2ab: lifetime error against occupancy (a) and number of delays (b), and what a 1 % and a 10 %
lifetime error look like as populations (c, d).  Run from the repository root after fig_part2_drafts.py's data.
(a, b): quality grid, qFo-Fo, pooled sorted-lifetime error, median and IQR of 10 replicates.
(c, d): one replicate each from examples_3A.py (qFo-Fo): 2.5 A with 8 delays, 3.0 A at b = 5 %: recovered p(t) = expm(K t) p0 against the truth.
-> paper/planning/drafts/fig_part2ab.pdf/.png, Prism CSVs in paper/planning/drafts/csv/
"""
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import expm

g = runpy.run_path("paper/scripts/fig_part2_drafts.py")
so, sd, line, deco, COL, offs, RES, OUT = (g[k] for k in ("so", "sd", "line", "deco", "COL", "offs", "RES", "OUT"))
plt.close("all")
EX = [("paper/planning/drafts/examples_3A/n8_25/qfofo_2.5_0.npz", "2.5 Å, 8 delays, b = 30 %"),
      ("paper/planning/drafts/examples_3A/b5/qfofo_3.0_0.npz", "3.0 Å, 28 delays, b = 5 %")]
STATES = ["dark", "I1", "I2", "I3", "I4", "I5"]
SC = ["#8a8a85", "#2a78d6", "#eb6834", "#1baf7a", "#c98500", "#d55181"]

fig = plt.figure(figsize=(7.2, 6.1), constrained_layout=True)
gs = fig.add_gridspec(2, 2)
ax = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]
for d in RES:
    line(ax[0], so[so.d == d], "b_pct", "e", COL[d], f"{d:.1f} Å", offs[d])
    line(ax[1], sd[sd.d == d], "n", "e", COL[d], f"{d:.1f} Å", offs[d])
deco(ax[0], "occupancy b (%)", "lifetime error (%)")
deco(ax[1], "number of delays", "lifetime error (%)")
ax[0].set_xticks([5, 10, 15, 20, 30, 50], ["5", "10", "15", "20", "30", "50"])
ax[1].set_xticks([6, 8, 10, 14, 20, 28, 40], ["6", "8", "10", "14", "20", "28", "40"])
for a in ax[:2]:
    a.minorticks_off()
ax[0].set_title("(a) occupancy, 28 delays")
ax[1].set_title("(b) number of delays, b = 30 %")
ax[1].legend(fontsize=7, title="resolution", title_fontsize=7)

rows = {}
for a, (path, lab), tag in zip(ax[2:], EX, "cd"):
    z = np.load(path, allow_pickle=True)
    t, K = z["t"], z["K"]
    k_true = 1 / z["tau_true"]
    Kt = np.zeros((6, 6))
    for j in range(5):
        Kt[j + 1, j], Kt[j, j] = k_true[j], -k_true[j]
    tf = np.logspace(-10, -1, 300)
    cur = lambda M: np.array([expm(M * x) @ np.eye(6)[0] for x in tf]).T
    Pr, Pt = cur(K), cur(Kt)
    for j in range(6):
        a.semilogx(tf, Pt[j], ":", color="k", lw=1.0)
        a.semilogx(tf, Pr[j], "-", color=SC[j], lw=1.6, label=STATES[j])
    a.plot(t, np.full_like(t, -0.04), "|", color="#5f5f5a", ms=4)
    k = np.array([K[j + 1, j] for j in range(5)])
    lg = np.log(np.where(k > 0, k_true / np.where(k > 0, k, 1), np.inf))
    e = min(100 * (np.exp(np.sqrt(np.mean(lg ** 2))) - 1), 1000)
    m = 100 * np.mean(0.5 * np.abs(Pr - Pt).sum(0))
    a.set(ylim=(-0.07, 1.05), xlabel="delay (s)", ylabel="population")
    a.set_title(f"({tag}) {lab}: lifetime error {e:.0f} %", fontsize=8.5)
    a.text(0.02, 0.97, f"molecules in wrong state {m:.0f} %", transform=a.transAxes, fontsize=7, va="top")
    a.spines[["top", "right"]].set_visible(False)
    rows[tag] = dict(delay_s=tf, **{f"{s}_true": Pt[j] for j, s in enumerate(STATES)},
                     **{f"{s}_recovered": Pr[j] for j, s in enumerate(STATES)})
ax[2].plot([], [], ":", color="k", label="true")
fig.legend(*ax[2].get_legend_handles_labels(), fontsize=7, ncol=7, loc="outside lower center", frameon=False)
fig.suptitle("2ab draft: qFo–Fo, donor errors; (a, b) median and IQR of 10 replicates, dotted 10 %",
             x=0.01, ha="left", fontsize=9)
fig.savefig(f"{OUT}/fig_part2ab.pdf"); fig.savefig(f"{OUT}/fig_part2ab.png", dpi=150)
for tag, r in rows.items():
    pd.DataFrame(r).to_csv(f"{OUT}/csv/prism_part2ab_{tag}_example_populations.csv", index=False, float_format="%.5g")
