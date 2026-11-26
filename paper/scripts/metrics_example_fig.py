"""Example: ways to rate a kinetic fit, for one input (qFo-Fo, 2.0 A, b = 30 %, 28 delays, donor errors).
Top row: one replicate (needs metrics_example_run.py output). Bottom row: the 10 stored replicates from ra.
Usage: python3 paper/scripts/metrics_example_fig.py <dir with metrics_run.npz>"""
import glob, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

z = np.load(sys.argv[1] + "/metrics_run.npz")
STATES = ["dark*", "I1", "I2", "I3", "I4", "I5"]
STEPS = ["dark→I1", "I1→I2", "I2→I3", "I3→I4", "I4→I5"]
C = ["#8a8a85", "#2a78d6", "#eb6834", "#1baf7a", "#c98500", "#d55181"]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titlelocation": "left", "legend.frameon": False,
                     "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(2, 4, figsize=(14, 6.4), constrained_layout=True)
t = z["t"]

# (a) fit to the data: SVD of data vs error-free data, plus LOF
a = ax[0, 0]
k = np.arange(1, 16)
a.semilogy(k, z["sv"][:15], "o-", color="#2a78d6", label="noisy data")
a.semilogy(k, z["sv_true"][:15], "s--", color="#8a8a85", label="same data, no errors")
a.axvline(5.5, ls=":", color="k", lw=0.8)
a.text(5.7, z["sv"][0] * 0.5, "5 kinetic\ncomponents", fontsize=7)
a.set(title="(a) Fit to the data: SVD and lack of fit", xlabel="component", ylabel="singular value")
a.text(0.97, 0.97, f"LOF = {float(z['lof']):.4f}", transform=a.transAxes, ha="right", va="top", fontsize=8)
a.legend(fontsize=7, loc="lower left")

# (b) data vs fit for three voxels with the largest change
a = ax[0, 1]
X, fit = z["X"], z["fit"]
idx = np.argsort(np.abs(z["Xtrue"]).max(1))[-3:]
for i, v in enumerate(idx):
    s = np.abs(z["Xtrue"][v]).max()
    a.semilogx(t, X[v] / s + 2.2 * i, "o", ms=2.5, color=C[i + 1], alpha=0.7)
    a.semilogx(t, fit[v] / s + 2.2 * i, "-", color=C[i + 1])
a.set(title="(b) Data (points) and fit (lines), 3 voxels", xlabel="delay (s)", ylabel="scaled difference density + offset", yticks=[])
res = X - fit
a.text(0.02, 0.97, f"residual RMS / data RMS = {np.sqrt(np.mean(res**2) / np.mean(X**2)):.2f}", transform=a.transAxes, va="top", fontsize=7)

# (c) populations
a = ax[0, 2]
for j in range(6):
    a.semilogx(t, z["Pkin"][j], "--", color=C[j], lw=1)
    a.semilogx(t, z["P"][j], "-", color=C[j], lw=1.6, label=STATES[j])
a.set(title="(c) Mechanism: populations (solid) vs truth (dashed)", xlabel="delay (s)", ylabel="population of triggered molecules")
a.text(0.97, 0.55, f"max error {np.abs(z['P'] - z['Pkin']).max():.3f}", transform=a.transAxes, ha="right", fontsize=8)
a.legend(fontsize=6.5, ncol=2, loc="center left")

# (d) states: recovered vs true map values (one state) + CC per state
a = ax[0, 3]
A, Aq = z["A"], z["Aq"]
cc = [np.corrcoef(A[:, i], Aq[:, i])[0, 1] for i in range(5)]
i3 = 2
sc = np.dot(A[:, i3], Aq[:, i3]) / np.dot(A[:, i3], A[:, i3])
a.plot(Aq[:, i3], sc * A[:, i3], ".", ms=1, color=C[3], alpha=0.4)
lim = np.abs(Aq[:, i3]).max(); a.plot([-lim, lim], [-lim, lim], "k:", lw=0.8)
a.set(title="(d) States: recovered vs true map (I3)", xlabel="true difference density (I3)", ylabel="recovered (scaled)")
a.text(0.03, 0.97, "CC per state\n" + "\n".join(f"{s}: {c:.2f}" for s, c in zip(STATES[1:], cc)), transform=a.transAxes, va="top", fontsize=7)

# bottom row: 10 replicates (stored ra results)
reps = [json.load(open(f))["inputs"]["FoFo maps, q-weighted"] for f in sorted(glob.glob("ra_inputs_check/results/2.0_[0-9]*.json"))]
L = np.array([r["lifetime_err_pct"] for r in reps]); W = np.array([r["worst"] for r in reps])
PE = np.array([r["pop_err"] for r in reps]); RK = np.array([r["rank_gd"] for r in reps]); LOF = np.array([r["lof"] for r in reps])
a = ax[1, 0]
for j in range(5):
    a.plot(np.full(len(L), j) + np.linspace(-0.15, 0.15, len(L)), L[:, j], "o", ms=3.5, color=C[j + 1])
a.axhspan(-10, 10, color="#1baf7a", alpha=0.08); a.axhline(0, color="k", lw=0.6)
a.set_xticks(range(5), STEPS, fontsize=7)
a.set(title="(e) Lifetimes: error per step, 10 replicates", ylabel="lifetime error (%)")
a = ax[1, 1]
a.plot(range(1, 11), PE, "o", color="#2a78d6")
a.axhline(0.1, ls=":", color="k", lw=0.8)
a.set(title="(f) Mechanism: population error per replicate", xlabel="replicate", ylabel="largest population error", yscale="log", ylim=(1e-3, 1))
a = ax[1, 2]
tol = [5, 10, 20]
a.bar([f"lifetimes\n±{x} %" for x in tol] + ["population\nerror < 0.1"], [np.mean(W <= x) for x in tol] + [np.mean(PE < 0.1)],
      color=["#2a78d6"] * 3 + ["#eb6834"], width=0.6)
a.set(title="(g) Success rate over replicates", ylabel="fraction of runs", ylim=(0, 1.05))
a = ax[1, 3]
a.plot(range(1, 11), LOF, "o", color="#8a8a85", label="LOF")
a.set(title="(h) Checks without the truth: LOF and rank estimate", xlabel="replicate", ylabel="lack of fit")
a.axhline(1.02, ls=":", color="k", lw=0.8)
b = a.twinx(); b.plot(range(1, 11), RK, "s", color="#d55181", label="rank (Gavish–Donoho)"); b.set_ylabel("estimated rank (true: 6)", color="#d55181")
b.set_ylim(0, 8)
for r in ax.flat: r.grid(alpha=0.3, lw=0.5)
fig.suptitle("Ways to rate a kinetic fit: qFo–Fo maps, 2.0 Å, b = 30 %, 28 delays, donor errors", x=0.01, ha="left", fontsize=10, weight="bold")
fig.savefig("paper/planning/metrics_example.pdf"); fig.savefig("paper/planning/metrics_example.png", dpi=120)
print("W", W.round(1), "PE", PE.round(3), "RK", RK, "LOF", LOF.round(4))
