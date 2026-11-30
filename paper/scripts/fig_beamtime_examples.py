"""Draft: three example samples, the same beamtime split over 10, 20 or 30 delays (examples_beamtime.py).
Each panel: recovered (solid) and true (dashed) populations of the replicate nearest the median lifetime error.
-> paper/planning/drafts/fig_beamtime_examples.pdf/.png, summary CSV and Prism population tables
"""
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import expm

OUT = "paper/planning/drafts"
CASES = [("d15_b10", "1.5 Å, b = 10 %"), ("d20_b20", "2.0 Å, b = 20 %"), ("d30_b30", "3.0 Å, b = 30 %")]
# patterns: N_ref = patterns for one dataset at k = 1, from its dark-dark R_iso and the lysozyme calibration
# (counting part 8.2/sqrt(n), x sqrt(2) for P2(1)2(1)2(1)); beamtime B (in N_ref units) split 1:1 dark : delays
BUDGET = {"d15_b10": 60.0, "d20_b20": 16.0, "d30_b30": 11.0}
RDD_K1 = {"d15_b10": 0.055, "d20_b20": 0.055, "d30_b30": 0.072}   # dark-dark R_iso at k = 1 (quality grid)
NREF = {c: (8.2 * 2 ** 0.5 / r) ** 2 for c, r in RDD_K1.items()}
NS = [10, 20, 30]
RI = pd.concat(pd.read_csv(f) for f in glob.glob(f"{OUT}/examples_beamtime/riso_*.csv")).groupby(["case", "delays"]).median(numeric_only=True)
SC = ["#8a8a85", "#2a78d6", "#eb6834", "#1baf7a", "#c98500", "#d55181"]
ST = ["dark", "I1", "I2", "I3", "I4", "I5"]
tf = np.logspace(-10, -1, 300)


def score(z):
    K, kt = z["K"], 1 / z["tau_true"]
    Kt = np.zeros((6, 6))
    for j in range(5):
        Kt[j + 1, j], Kt[j, j] = kt[j], -kt[j]
    k = np.array([K[j + 1, j] for j in range(5)])
    lg = np.log(np.where(k > 0, kt / np.where(k > 0, k, 1), np.inf))
    e = min(100 * (np.exp(np.sqrt(np.mean(lg ** 2))) - 1), 1e4)
    P = np.array([expm(K * x)[:, 0] for x in tf]).T
    Pt = np.array([expm(Kt * x)[:, 0] for x in tf]).T
    return e, 100 * np.mean(0.5 * np.abs(P - Pt).sum(0)), P, Pt


fig, ax = plt.subplots(3, 3, figsize=(9.6, 8.4), constrained_layout=True, sharex=True, sharey=True)
summ = []
for i, (case, lab) in enumerate(CASES):
    for jn, n in enumerate(NS):
        runs = []
        for f in sorted(glob.glob(f"{OUT}/examples_beamtime/{case}_n{n}/*.npz")):
            z = np.load(f, allow_pickle=True)
            e, m, P, Pt = score(z)
            runs.append((e, m, P, Pt, z["t"], f))
        es = np.array([r[0] for r in runs])
        med = np.median(es)
        e, m, P, Pt, t, f = runs[int(np.argmin(np.abs(es - med)))]
        a = ax[i, jn]
        for j in range(6):
            a.semilogx(tf, Pt[j], "--", color="k", lw=0.9)
            a.semilogx(tf, P[j], "-", color=SC[j], lw=1.5, label=ST[j])
        a.plot(t, np.full_like(t, -0.05), "|", color="#5f5f5a", ms=4)
        a.set_ylim(-0.08, 1.05)
        q = RI.loc[(case, n)]
        ppd = NREF[case] * BUDGET[case] / (2 * n)
        a.set_title(f"{n} delays × ~{ppd / 1e3:.0f}k patterns\n"
                    f"R$_{{iso}}$ light–dark / dark–dark {100 * q.riso_light_dark:.1f} / {100 * q.riso_dark_dark:.1f} % = {q.ratio:.2f}\n"
                    f"lifetime error {med:.0f} % (range {es.min():.0f}–{es.max():.0f} %)", loc="left", fontsize=7.5)
        a.spines[["top", "right"]].set_visible(False)
        summ.append(dict(sample=lab, delays=n, patterns_per_delay=ppd, total_patterns=NREF[case] * BUDGET[case], riso_light_dark=q.riso_light_dark, riso_dark_dark=q.riso_dark_dark, ratio=q.ratio, median_err=med, min_err=es.min(), max_err=es.max(),
                         median_wrong_state=float(np.median([r[1] for r in runs])), example=f.split("/")[-1]))
        pd.DataFrame(dict(delay_s=tf, **{f"{s}_true": Pt[j] for j, s in enumerate(ST)},
                          **{f"{s}_recovered": P[j] for j, s in enumerate(ST)})).to_csv(
            f"{OUT}/csv/prism_beamtime_{case}_n{n}_populations.csv", index=False, float_format="%.5g")
for a in ax[-1]:
    a.set_xlabel("time (s)")
for a, (case, lab) in zip(ax[:, 0], CASES):
    a.set_ylabel(f"{lab}\ntotal ~{NREF[case] * BUDGET[case] / 1e6:.1f} M patterns\n\npopulation", fontsize=8)
ax[0, 0].plot([], [], "--", color="k", label="truth")
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=7, frameon=False, fontsize=8)
fig.suptitle("Same total beamtime per sample, split over 10, 20 or 30 delays (qFo–Fo, 10 replicates; panel = replicate nearest the median)",
             x=0.01, ha="left", fontsize=9)
fig.savefig(f"{OUT}/fig_beamtime_examples.pdf"); fig.savefig(f"{OUT}/fig_beamtime_examples.png", dpi=140)
s = pd.DataFrame(summ)
s.to_csv(f"{OUT}/examples_beamtime/summary.csv", index=False, float_format="%.3g")
print(s.round(2).to_string(index=False))
