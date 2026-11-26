"""Run one noisy replicate (qFo-Fo, 2.0 A, seed 0) and keep the full output for the
metrics example figure: data, fit, populations, maps.  -> $OUT/metrics_run.npz"""
import os, sys
os.environ.setdefault("F_ACT", "0.3"); os.environ.setdefault("DARK_START", "1"); os.environ.setdefault("STATE_SET", "states_clean")
sys.path.insert(0, "pdb_modelling"); sys.path.insert(0, ".")
import numpy as np
import sweep, analyse as an, populations as pop, resolve as rs, lowrank as lr

d, seed = 2.0, 0
OUT = sys.argv[1]
D = sweep.simulate_data(dict(n_delays=28, f=0.3, dmin=d, noise="donor"), seed)
hkl, Fs, cell, sg, t, Pkin, Fd = (D[k] for k in ("hkl", "Fs", "cell", "sg", "t", "Pkin", "Fd"))
Fd_o, Ft_o = D["Fd_obs"], D["Ft_obs"]
sdF = np.sqrt(D["sigF_d"] ** 2 + np.mean(D["sigF_t"] ** 2, 0))
an.SPACING = d / 3
size = [int(np.ceil(p / an.SPACING / 2) * 2) for p in (cell.a, cell.b, cell.c)]
m = an.make_masks(size, cell)["cofactor"]
ph = np.exp(1j * np.angle(Fd))
rho = np.array([an.to_map(hkl, F, cell, sg, size)[m] for F in Fs])
dF = Ft_o - Fd_o
ms = np.mean(dF ** 2, 0)
q = 1 / (1 + sdF ** 2 / np.mean(sdF ** 2) + 0.05 * ms / np.mean(ms))
X = np.array([an.to_map(hkl, q * dd * ph, cell, sg, size)[m] for dd in dF]).T
Aq = np.array([an.to_map(hkl, q * (np.abs(F) - np.abs(Fs[0])) * ph, cell, sg, size)[m] for F in Fs[1:]]).T
# error-free version of the same maps (to show what the noise hides)
Xtrue = np.array([an.to_map(hkl, q * dd * ph, cell, sg, size)[m] for dd in (np.abs(D["Ft"]) - np.abs(Fd))]).T
r = rs.resolve(X, t, n=6, p0=np.eye(6)[0], g=rho[0], g_floor=1.2 * rho[0].min(), n_random=0, max_rows=8000, seed=seed)
perm, _, _ = lr.match(Aq.T, r["A"].T)
rest = [j for j in range(6) if j not in list(perm)]
P = np.vstack([r["P"][rest], r["P"][perm]]); A = r["A"][:, perm]
sv = np.linalg.svd(X, compute_uv=False); sv_true = np.linalg.svd(Xtrue, compute_uv=False)
fit = r["A"] @ r["P"]
np.savez(os.path.join(OUT, "metrics_run.npz"), t=t, P=P, Pkin=Pkin, A=A, Aq=Aq, X=X, Xtrue=Xtrue, fit=fit,
         rates=r["rates"], tau_true=np.array(sorted([pop.TAU_FORM] + list(pop.LIFETIMES))), lof=r["lof"],
         sv=sv, sv_true=sv_true, K=r["K"])
print("lof", r["lof"], "tau", sorted(1 / r["rates"]))
