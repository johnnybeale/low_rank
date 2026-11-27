"""Draft: populations for the two failing 3.0 A cases of Fig. 2ab (replicate 0 of examples_3A.py):
6 delays (b = 30 %) and b = 5 % (28 delays), qFo-Fo.  -> paper/planning/drafts/fig_part2ab_3A_examples.pdf + CSVs"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import expm

OUT = "paper/planning/drafts"
STATES = ["dark", "I1", "I2", "I3", "I4", "I5"]
SC = ["#8a8a85", "#2a78d6", "#eb6834", "#1baf7a", "#c98500", "#d55181"]
CASES = [("n6", 0, "(a) 3.0 Å, 6 delays, b = 30 %"), ("b5", 0, "(b) 3.0 Å, b = 5 %, 28 delays")]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
for a, (c, s, title) in zip(ax, CASES):
    z = np.load(f"{OUT}/examples_3A/{c}/qfofo_3.0_{s}.npz")
    t, K, kt = z["t"], z["K"], 1 / z["tau_true"]
    Kt = np.zeros((6, 6))
    for j in range(5):
        Kt[j + 1, j], Kt[j, j] = kt[j], -kt[j]
    tf = np.logspace(-10, -1, 300)
    cur = lambda M: np.array([expm(M * x)[:, 0] for x in tf]).T
    P, Pt = cur(K), cur(Kt)
    k = np.array([K[j + 1, j] for j in range(5)])
    lg = np.log(np.where(k > 0, kt / np.where(k > 0, k, 1), np.inf))
    e = min(100 * (np.exp(np.sqrt(np.mean(lg ** 2))) - 1), 1000)
    m = 100 * np.mean(0.5 * np.abs(P - Pt).sum(0))
    for j in range(6):
        a.semilogx(tf, Pt[j], ":", color="k", lw=1.0)
        a.semilogx(tf, P[j], "-", color=SC[j], lw=1.6, label=STATES[j])
    a.plot(t, np.full_like(t, -0.04), "|", color="#5f5f5a", ms=5)
    a.set(ylim=(-0.07, 1.05), xlabel="delay (s)", ylabel="population")
    a.set_title(f"{title}\nlifetime error {e:.0f} %, wrong state {m:.0f} %", loc="left", fontsize=8.5)
    a.spines[["top", "right"]].set_visible(False)
    pd.DataFrame(dict(delay_s=tf, **{f"{s_}_true": Pt[j] for j, s_ in enumerate(STATES)},
                      **{f"{s_}_recovered": P[j] for j, s_ in enumerate(STATES)})).to_csv(
        f"{OUT}/csv/prism_part2ab_3A_{c}_example_populations.csv", index=False, float_format="%.5g")
ax[0].plot([], [], ":", color="k", label="true")
fig.legend(*ax[0].get_legend_handles_labels(), fontsize=7, ncol=7, loc="outside lower center", frameon=False)
fig.savefig(f"{OUT}/fig_part2ab_3A_examples.pdf"); fig.savefig(f"{OUT}/fig_part2ab_3A_examples.png", dpi=150)
