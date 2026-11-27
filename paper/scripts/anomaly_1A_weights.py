"""1.0 A anomaly: the same simulated data (b = 30 %, 28 delays, donor errors) analysed as maps weighted by q (as in
the paper), q with 40,000 constraint rows, 1/sigma, and no weight; pooled step lifetime error (unsorted).
Usage: python3 paper/scripts/anomaly_1A_weights.py D SEED OUT.json   (results: paper/planning/anomaly_1A/)"""
import os, sys, json, time
os.environ.setdefault("F_ACT", "0.3"); os.environ.setdefault("DARK_START", "1"); os.environ.setdefault("STATE_SET", "states_clean")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "pdb_modelling"), ROOT]
os.chdir(ROOT)
import numpy as np
import sweep, analyse as an, populations as pop, resolve as rs, lowrank as lr
d, seed, out = float(sys.argv[1]), int(sys.argv[2]), os.path.abspath(sys.argv[3])
D = sweep.simulate_data(dict(n_delays=28, f=0.3, dmin=d, noise="donor"), seed)
hkl, Fs, cell, sg, t, Fd = (D[k] for k in ("hkl", "Fs", "cell", "sg", "t", "Fd"))
Fd_o, Ft_o = D["Fd_obs"], D["Ft_obs"]
sdF = np.sqrt(D["sigF_d"] ** 2 + np.mean(D["sigF_t"] ** 2, 0))
tau_true = np.array(sorted([pop.TAU_FORM] + list(pop.LIFETIMES))); k_true = 1 / tau_true
dF = Ft_o - Fd_o
an.SPACING = d / 3
size = [int(np.ceil(p / an.SPACING / 2) * 2) for p in (cell.a, cell.b, cell.c)]
m = an.make_masks(size, cell)["cofactor"]
ph = np.exp(1j * np.angle(Fd))
rho = np.array([an.to_map(hkl, F, cell, sg, size)[m] for F in Fs])
ms = np.mean(dF ** 2, 0)
q = 1 / (1 + sdF ** 2 / np.mean(sdF ** 2) + 0.05 * ms / np.mean(ms))
s = 1 / sdF; s = s / s.max()
res = dict(d=d, seed=seed, donor=str(D["extra"].get("donor", "")), n_refl=len(hkl), n_vox=int(m.sum()),
           q_stats=[float(np.percentile(q, p)) for p in (1, 10, 50, 90, 99)],
           corr_q_invsig=float(np.corrcoef(q, 1 / sdF)[0, 1]), runs={})
def score(w, max_rows):
    X = np.array([an.to_map(hkl, w * dd * ph, cell, sg, size)[m] for dd in dF]).T
    A_true = np.array([an.to_map(hkl, w * (np.abs(F) - np.abs(Fs[0])) * ph, cell, sg, size)[m] for F in Fs[1:]]).T
    r = rs.resolve(X, t, n=6, p0=np.eye(6)[0], g=rho[0], g_floor=1.2 * rho[0].min(), n_random=0, max_rows=max_rows, seed=seed)
    perm, _, _ = lr.match(A_true.T, r["A"].T); order = [j for j in range(6) if j not in list(perm)] + list(perm)
    K = r["K"][np.ix_(order, order)]; k = np.array([K[j + 1, j] for j in range(5)])
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log(np.where(k > 0, k_true / k, np.inf))
    return min(100 * (np.exp(np.sqrt(np.mean(lg ** 2))) - 1), 1000)
for name, w, mr in [("q", q, 8000), ("q_rows40k", q, 40000), ("invsigma", s, 8000), ("ones", np.ones_like(q), 8000)]:
    t0 = time.time(); res["runs"][name] = score(w, mr); print(d, seed, name, round(res["runs"][name], 2), round(time.time() - t0), "s", flush=True)
json.dump(res, open(out, "w"), indent=1)
