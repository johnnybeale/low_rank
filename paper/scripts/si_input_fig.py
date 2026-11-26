"""SI figure for one input and resolution: populations, lifetimes per step, population error per
state and the recovered mechanism, over the noisy replicates (output of si_runs.py).
Usage: python3 paper/scripts/si_input_fig.py RUNDIR INPUT D  -> paper/figures/si/si_<input>_<d>.pdf + CSVs
"""
import glob, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import expm

RUN, inp, d = sys.argv[1], sys.argv[2], float(sys.argv[3])
CSTYLE = os.environ.get("C_STYLE", "lin")   # lin | abslog | symlog
NAME = {"fofo": "Fo–Fo maps", "qfofo": "qFo–Fo maps", "dF": "ΔF", "dF_sigma": "ΔF/σ", "dI": "ΔI", "dI_sigma": "ΔI/σ"}[inp]
STATES = ["dark*", "I1", "I2", "I3", "I4", "I5"]
STEPS = ["dark*→I1", "I1→I2", "I2→I3", "I3→I4", "I4→I5"]
C = ["#8a8a85", "#2a78d6", "#eb6834", "#1baf7a", "#c98500", "#d55181"]
TOL_T, TOL_P, EDGE = 10.0, 0.1, 0.05      # lifetime tolerance (%), population tolerance, edge threshold (x slowest rate)
OUT = "paper/figures/si"; os.makedirs(f"{OUT}/csv", exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titlelocation": "left", "legend.frameon": False,
                     "font.family": "DejaVu Sans"})

runs = []
ref = None
if os.path.exists(f"{RUN}/{inp}_{d:.1f}_-1.npz"):
    zr = np.load(f"{RUN}/{inp}_{d:.1f}_-1.npz", allow_pickle=True)
    ref = None if bool(zr["failed"]) else {k: zr[k] for k in zr.files}
for f in sorted(glob.glob(f"{RUN}/{inp}_{d:.1f}_[0-9]*.npz"), key=lambda p: int(p.rsplit("_", 1)[1][:-4])):
    z = np.load(f, allow_pickle=True)
    runs.append(None if bool(z["failed"]) else {k: z[k] for k in z.files})
ok = [r for r in runs if r is not None]
n, nf = len(runs), sum(r is None for r in runs)
t, Pkin = ok[0]["t"], ok[0]["Pkin"]

# per replicate: lifetime error per step, population error per state, edges found
L = np.array([100 * (r["tau"] / r["tau_true"] - 1) for r in ok])
PE = np.array([np.abs(r["P"] - r["Pkin"]).max(1) for r in ok])
true_edges = np.zeros((6, 6), bool)
for j in range(5):
    true_edges[j + 1, j] = True                       # K[i, j]: from j to i
edges = []
for r in ok:
    K = r["K"].copy(); np.fill_diagonal(K, 0)
    kmin = np.min(1 / r["tau"])
    edges.append(np.abs(K) > EDGE * kmin)
edges = np.array(edges)
correct = np.array([np.array_equal(e, true_edges) for e in edges])
within_T = np.all(np.abs(L) <= TOL_T, 1)

fig, axs = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
ax = axs.flat
# (a) populations: smooth curves from the rate matrices, p(t) = expm(K t) p0
a = ax[0]
tf = np.logspace(np.log10(t[0]), np.log10(t[-1]), 400)
p0 = np.eye(6)[0]
curve = lambda K: np.array([expm(K * x) @ p0 for x in tf]).T
k_true = 1 / ok[0]["tau_true"]
K_true = np.zeros((6, 6))
for j in range(5):
    K_true[j + 1, j] = k_true[j]; K_true[j, j] = -k_true[j]
Ptrue_f = curve(K_true)
for r in ok:
    Pf = curve(r["K"])
    for j in range(6):
        a.semilogx(tf, Pf[j], "-", color=C[j], lw=1.2, alpha=0.5)
for j in range(6):
    a.semilogx(tf, Ptrue_f[j], ":", color="k", lw=0.9)
    a.plot([], [], color=C[j], label=STATES[j])
a.plot(t, np.full_like(t, -0.035), "|", color="#5f5f5a", ms=5)
a.plot([], [], "k:", lw=0.9, label="true")
a.plot([], [], "|", color="#5f5f5a", label="measured delays")
a.set(title="(a) Populations, all replicates", xlabel="delay (s)", ylabel="population of triggered molecules", ylim=(-0.06, 1.08))
a.legend(fontsize=6.5, ncol=2, loc="center left")
# (b) lifetimes per step
a = ax[1]
jit = np.linspace(-0.18, 0.18, len(ok))
for j in range(5):
    a.plot(j + jit, L[:, j], "o", ms=3.5, color=C[j + 1])
    a.text(j, 0.97, f"{np.sum(np.abs(L[:, j]) <= TOL_T)}/{n}", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, color="#1b7a4f")
a.axhspan(-TOL_T, TOL_T, color="#1baf7a", alpha=0.08); a.axhline(0, color="k", lw=0.6)
lim = max(15, np.nanmax(np.abs(L)) * 1.3); a.set_ylim(-lim, lim)
a.set_xticks(range(5), STEPS, fontsize=7)
a.set_title(f"(b) Lifetime error per step  (all five within ±{TOL_T:g} %: {within_T.sum()}/{n})")
a.set_ylabel("lifetime error (%)")
# (c) population error against delay: recovered - true, smooth, per replicate and state
a = ax[2]
lim_c = max(0.12, 1.15 * max(np.abs(curve(r["K"]) - Ptrue_f).max() for r in ok))
a.axhspan(-TOL_P, TOL_P, color="#1baf7a", alpha=0.10, zorder=0)
a.axhline(0, color="k", lw=1.0, zorder=1)
for r in ok:
    D_ = curve(r["K"]) - Ptrue_f
    for j in range(6):
        a.semilogx(tf, np.abs(D_[j]) if CSTYLE == "abslog" else D_[j], "-", color=C[j], lw=1.0, alpha=0.6)
if CSTYLE == "abslog":
    a.set_yscale("log"); a.set_ylim(1e-5, 2)
    a.axhline(TOL_P, color="#1b7a4f", lw=0.8, ls="--")
    a.text(tf[2], TOL_P * 1.15, f"tolerance {TOL_P:g}", fontsize=7, color="#1b7a4f")
    a.text(tf[2], 1.2e-5, "correct: error → 0 (off the bottom of a log axis)", fontsize=7)
    a.set(xlabel="delay (s)", ylabel="|recovered − true population|", xlim=ax[0].get_xlim())
elif CSTYLE == "symlog":
    a.set_yscale("symlog", linthresh=1e-3); a.set_ylim(-1.2, 1.2)
    a.text(tf[2], 0.0012, "correct: recovered = true", fontsize=7, va="bottom")
    a.text(tf[2], TOL_P * 1.1, f"tolerance ±{TOL_P:g}", fontsize=7, color="#1b7a4f")
    a.set(xlabel="delay (s)", ylabel="recovered − true population (symmetric log)", xlim=ax[0].get_xlim())
else:
    a.text(tf[2], 0.004, "correct: recovered = true", fontsize=7, va="bottom")
    a.text(tf[2], TOL_P, f"tolerance ±{TOL_P:g}", fontsize=7, va="bottom", color="#1b7a4f")
    a.set(xlabel="delay (s)", ylabel="recovered − true population", ylim=(-lim_c, lim_c), xlim=ax[0].get_xlim())
a.plot(t, np.full_like(t, a.get_ylim()[0] * (0.97 if CSTYLE != "abslog" else 1.6)), "|", color="#5f5f5a", ms=5)
a.set_title(f"(c) Population error against delay  (all within ±{TOL_P:g}: {np.all(PE < TOL_P, 1).sum()}/{n};"
            " same delay axis as (a))")
# (d) mechanism: rate constant of each true step, recovered vs true
a = ax[3]
k_true = 1 / ok[0]["tau_true"]                      # step j -> j+1
def step_rates(r):
    return np.array([r["K"][j + 1, j] for j in range(5)])
def extra_edges(r):
    K = r["K"].copy(); np.fill_diagonal(K, 0)
    K[true_edges] = 0
    return int(np.sum(np.abs(K) > EDGE * np.min(1 / r["tau"])))
KR = np.array([step_rates(r) for r in ok])
ES = 100 * (k_true / np.where(KR > 0, KR, np.nan) - 1)          # error of each step's lifetime 1/k, %
YL = 100                                                          # axis limit; beyond it: arrow + value
for j in range(5):
    y = ES[:, j]
    inside = np.abs(y) <= YL
    a.plot((j + jit)[inside], y[inside], "o", ms=3.5, color=C[j + 1])
    up = np.sum(~inside & ~(y < 0))            # above the axis, or step not found
    dn = np.sum(~inside & (y < 0))
    n_nf = np.sum(np.isnan(y))
    if up:
        a.plot(j, YL * 0.9, "^", ms=6, color=C[j + 1])
        a.text(j, YL * 0.78, f"{up} > +{YL}%" + (f"\n({n_nf} not found)" if n_nf else ""), ha="center", va="top",
               fontsize=6.3, color=C[j + 1])
    if dn:
        a.plot(j, -YL * 0.9, "v", ms=6, color=C[j + 1])
        a.text(j, -YL * 0.78, f"{dn} < −{YL}%", ha="center", va="bottom", fontsize=6.3, color=C[j + 1])
    a.text(j, 0.985, f"{np.sum(np.abs(y) <= TOL_T)}/{n}", transform=a.get_xaxis_transform(), ha="center", va="top",
           fontsize=7.5, color="#1b7a4f")
if ref is not None:
    er = 100 * (k_true / step_rates(ref) - 1)
    for j in range(5):
        v = er[j]
        a.plot(j + 0.32, np.clip(v, -YL * 0.9, YL * 0.9), "*", ms=8, mfc="none", mec="k", mew=0.8)
        if abs(v) > YL:
            a.text(j + 0.32, np.sign(v) * YL * 0.97, f"{v:+.0f}%", fontsize=6, ha="center", va="top" if v > 0 else "bottom")
    a.plot([], [], "*", ms=8, mfc="none", mec="k", label="error-free run")
    a.legend(fontsize=6.5, loc="lower right", bbox_to_anchor=(1, 0.05))
a.axhspan(-TOL_T, TOL_T, color="#1baf7a", alpha=0.08); a.axhline(0, color="k", lw=0.6)
a.set_ylim(-YL, YL)
a.set_xticks(range(5), STEPS, fontsize=7)
a.set_ylabel("lifetime error of the step (%)")
ex = [extra_edges(r) for r in ok]
ok_steps = np.all(np.abs(ES) <= TOL_T, 1)
a.text(0.01, 0.02, f"extra rate constants (not in the true scheme): {sum(e > 0 for e in ex)}/{n} runs",
       transform=a.transAxes, fontsize=6.8, color="#5f5f5a")
a.set_title(f"(d) Mechanism: lifetime of each step, not sorted  (all five within ±{TOL_T:g} %: {ok_steps.sum()}/{n})")

fig.suptitle(f"{NAME}, {d:.1f} Å, b = 30 %, 28 delays, donor errors, {n} replicates" + (f" ({nf} failed)" if nf else "")
             + f".  LOF {min(r['lof'] for r in ok):.4f}–{max(r['lof'] for r in ok):.4f}",
             x=0.01, ha="left", fontsize=9.5, weight="bold")
fig.savefig(f"{OUT}/si_{inp}_{d:.1f}.pdf"); fig.savefig(f"{OUT}/si_{inp}_{d:.1f}.png", dpi=120)

# CSVs for GraphPad
base = f"{OUT}/csv/si_{inp}_{d:.1f}"
pd.DataFrame(L, columns=STEPS).to_csv(f"{base}_b_lifetime_err_pct.csv", index_label="replicate")
pd.DataFrame(PE, columns=STATES).to_csv(f"{base}_c_population_err.csv", index_label="replicate")
pd.DataFrame(KR, columns=[f"k_{s}" for s in STEPS]).assign(**{f"true_{s}": k_true[j] for j, s in enumerate(STEPS)}).to_csv(f"{base}_d_step_rates.csv", index_label="replicate")
pd.DataFrame(np.column_stack([t] + [r["P"][j] for r in ok for j in range(6)] + [Pkin[j] for j in range(6)]),
             columns=["delay_s"] + [f"rep{i}_{s}" for i in range(len(ok)) for s in STATES] + [f"true_{s}" for s in STATES]
             ).to_csv(f"{base}_a_populations.csv", index=False, float_format="%.6g")
print(f"{NAME} {d}: lifetimes {within_T.sum()}/{n}, populations {np.all(PE < TOL_P, 1).sum()}/{n}, step rates {ok_steps.sum()}/{n}")
