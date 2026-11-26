"""Part 1 main figure: pooled errors per run, real-space vs reciprocal-space inputs.

Per run (from si_runs.py output, which keeps the rate matrix K and populations P):
  e_tau  typical lifetime error of a step: exp(RMS over the five steps of ln(tau_rec / tau_true)) - 1,
         with tau of step j->j+1 = 1 / K[j+1, j] (not sorted, so lifetimes on the wrong step count)
  m      fraction of triggered molecules in the wrong state, averaged over the (log-spaced) delays:
         mean_t 1/2 sum_j |p_rec,j(t) - p_true,j(t)|
Plot: x = resolution, all noisy replicates as dots, median line, error-free run as an open star.
Usage: python3 paper/scripts/fig_part1_pooled.py RUNDIR   -> paper/figures/fig_part1_pooled.pdf + CSV
"""
import glob, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUN = sys.argv[1] if len(sys.argv) > 1 else "ra_si_runs/results"
RES = [1.0, 1.5, 2.0, 2.5, 3.0]
GROUPS = {"Real space: difference maps": [("fofo", "Fo–Fo", "#2a78d6", "-"), ("qfofo", "qFo–Fo", "#2a78d6", "--")],
          "Reciprocal space: per reflection": [("dF", "ΔF", "#c98500", "-"), ("dF_sigma", "ΔF/σ", "#c98500", "--"),
                                               ("dI", "ΔI", "#d55181", "-"), ("dI_sigma", "ΔI/σ", "#d55181", "--")]}
REF_TAU, REF_M = 10.0, 5.0         # reference lines, %
CAP = 1e3                          # e_tau above this, failed runs and steps not found: drawn (and written) at CAP
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titlelocation": "left", "legend.frameon": False,
                     "font.family": "DejaVu Sans"})


def metrics(z):
    if bool(z["failed"]):
        return np.inf, 1.0
    k = np.array([z["K"][j + 1, j] for j in range(5)])
    tau_true = z["tau_true"]                       # sorted = step order for this sequential model
    with np.errstate(divide="ignore", invalid="ignore"):
        lr_ = np.log(np.where(k > 0, 1 / k, np.nan) / tau_true)
    e_tau = np.inf if np.isnan(lr_).any() else 100 * (np.exp(np.sqrt(np.mean(lr_ ** 2))) - 1)
    m = 100 * np.mean(0.5 * np.abs(z["P"] - z["Pkin"]).sum(0))
    return e_tau, m


rows = []
for f in glob.glob(f"{RUN}/*.npz"):
    inp, d, seed = os.path.basename(f)[:-4].rsplit("_", 2)
    e, m = metrics(np.load(f, allow_pickle=True))
    rows.append(dict(input=inp, resolution_A=float(d), seed=int(seed), e_tau_pct=e, m_wrong_pct=m))
df = pd.DataFrame(rows)
os.makedirs("paper/figures/csv", exist_ok=True)
df.sort_values(["input", "resolution_A", "seed"]).to_csv("paper/figures/csv/fig_part1_pooled_runs.csv", index=False,
                                                          float_format="%.5g")

fig, axs = plt.subplots(2, 2, figsize=(10, 6.8), sharex=True, sharey="row")
fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.08, hspace=0.22, wspace=0.08)
for col, (title, members) in enumerate(GROUPS.items()):
    for row, (key, ref, ylab, ylim) in enumerate([
            ("e_tau_pct", REF_TAU, "typical lifetime error of a step (%)", (0.1, CAP * 1.6)),
            ("m_wrong_pct", REF_M, "molecules in the wrong state (%)", (0.01, 100))]):
        a = axs[row, col]
        off = np.linspace(-0.06, 0.06, len(members))
        for (inp, lab, c, ls), o in zip(members, off):
            s = df[(df.input == inp) & (df.seed >= 0)]
            if s.empty:
                a.plot([], [], ls, color=c, label=f"{lab} (no data yet)")
                continue
            y = np.clip(s[key].replace(np.inf, CAP), None, CAP)
            a.scatter(s.resolution_A + o, y, s=9, color=c, alpha=0.55, lw=0)
            med = s.groupby("resolution_A")[key].median().clip(upper=CAP)
            a.plot(med.index + o, med.values, ls, color=c, lw=1.6, label=lab)
            e0 = df[(df.input == inp) & (df.seed < 0)]
            if not e0.empty and not inp.endswith("_sigma"):   # error-free: sigma-weighted = unweighted
                a.scatter(e0.resolution_A + o, np.clip(e0[key].replace(np.inf, CAP), None, CAP), s=55, marker="*",
                          facecolors="none", edgecolors=c, lw=0.9, zorder=4)
        a.axhline(ref, ls=":", color="k", lw=0.8)
        a.set(yscale="log", ylim=ylim)
        a.set_xticks(RES)
        a.grid(alpha=0.3, lw=0.5)
        if col == 0:
            a.set_ylabel(ylab)
        if row == 0:
            a.set_title(f"({'ab'[col]}) {title}")
            a.legend(loc="upper left", fontsize=7, ncol=2)
        else:
            a.set_title(f"({'cd'[col]}) Populations")
            a.set_xlabel("resolution (Å)")
axs[0, 0].text(0.99, 0.03, "dots: 10 replicates with donor errors; line: median; ☆: error-free (same for /σ)",
               transform=axs[0, 0].transAxes, ha="right", fontsize=6.5, color="#5f5f5a")
fig.suptitle("Which input? TtCarH, b = 30 %, 28 delays.  Pooled over all steps (top) and all states and delays (bottom)",
             x=0.01, y=0.985, ha="left", fontsize=9.5, weight="bold")
fig.savefig("paper/planning/drafts/fig_part1_pooled.pdf"); fig.savefig("paper/planning/drafts/fig_part1_pooled.png", dpi=120)
print(df.groupby(["input", "resolution_A"])[["e_tau_pct", "m_wrong_pct"]].median().round(2))

# ---- GraphPad Prism: XY tables with 10 replicate sub-columns per input (one file per metric).
# X = resolution; each input is one data set (10 replicates); error-free runs are extra data sets
# with the value in the first sub-column only. Undefined step errors (a step with no positive
# rate constant) are written as CAP so they show at the top of a log axis.
NAMES = {"fofo": "FoFo", "qfofo": "qFoFo", "dF": "dF", "dF_sigma": "dF_sigma", "dI": "dI", "dI_sigma": "dI_sigma"}
for key, fname in (("e_tau_pct", "lifetime"), ("m_wrong_pct", "population")):
    out = pd.DataFrame({"resolution_A": RES})
    for inp, nm in NAMES.items():
        for s in range(10):
            v = df[(df.input == inp) & (df.seed == s)].set_index("resolution_A")[key].clip(upper=CAP)
            out[f"{nm}_rep{s + 1}"] = [v.get(d, np.nan) for d in RES]
    for inp, nm in NAMES.items():
        if inp.endswith("_sigma"):
            continue                       # error-free: identical to the unweighted input
        v = df[(df.input == inp) & (df.seed < 0)].set_index("resolution_A")[key].clip(upper=CAP)
        out[f"{nm}_errorfree"] = [v.get(d, np.nan) for d in RES]
    out.to_csv(f"paper/figures/csv/prism_part1_pooled_{fname}.csv", index=False, float_format="%.5g")
