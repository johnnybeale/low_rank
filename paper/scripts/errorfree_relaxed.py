"""Error-free runs (b = 30 %, 28 delays) analysed with a relaxed floor test.

The floor test allows each state to dip 2 sigma_A below the floor, with sigma from the residual of the global fit.
Without measurement errors that residual is only the (small) nonlinearity of |F| and I, so the allowance is ~0.
Here sigma = max(sigma_fit, eps * RMS(X)) for a scan of eps; eps = 0 is the standard analysis.
Usage: python3 paper/scripts/errorfree_relaxed.py D  -> paper/planning/errorfree_relaxed/<d>.json
To repeat the two Figure S1 conditions, set EPS=0,0.05 and TAG=_s1.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Final

os.environ.setdefault("F_ACT", "0.3"); os.environ.setdefault("DARK_START", "1"); os.environ.setdefault("STATE_SET", "states_clean")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "pdb_modelling"), ROOT]
os.chdir(ROOT)
import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402
import sweep, analyse as an, populations as pop, resolve as rs, lowrank as lr  # noqa: E402,E401

EPS = [float(e) for e in os.environ.get("EPS", "0,1e-3,3e-3,1e-2,3e-2").split(",")]
d = float(sys.argv[1])
D = sweep.simulate_data(dict(n_delays=28, f=0.3, dmin=d, noise=False), 0)
hkl, Fs, cell, sg, t, Fd = (D[k] for k in ("hkl", "Fs", "cell", "sg", "t", "Fd"))
Fd_o, Ft_o = np.abs(Fd), np.abs(D["Ft"])
Id_o, It_o = Fd_o ** 2, Ft_o ** 2
k_true = 1 / np.array(sorted([pop.TAU_FORM] + list(pop.LIFETIMES)))
Kt = np.zeros((6, 6))
INITIAL_POPULATIONS: Final = np.eye(len(Kt))[0]
for j in range(5):
    Kt[j + 1, j], Kt[j, j] = k_true[j], -k_true[j]
tf = np.logspace(np.log10(t[0]), np.log10(t[-1]), 200)
Pt = np.array([expm(Kt * x)[:, 0] for x in tf]).T
Fa = np.abs(Fs)
dF = Ft_o - Fd_o
an.SPACING = d / 3
size = [int(np.ceil(p / an.SPACING / 2) * 2) for p in (cell.a, cell.b, cell.c)]
m = an.make_masks(size, cell)["cofactor"]
ph = np.exp(1j * np.angle(Fd))
rho = np.array([an.to_map(hkl, F, cell, sg, size)[m] for F in Fs])
inputs = {
    "fofo": (np.array([an.to_map(hkl, dd * ph, cell, sg, size)[m] for dd in dF]).T, rho[0], 1.2 * rho[0].min(), (rho[1:] - rho[0]).T),
    "dF": (dF.T, Fd_o, 0.0, (Fa[1:] - Fa[0]).T),
    "dI": ((It_o - Id_o).T, Id_o, 0.0, (Fa[1:] ** 2 - Fa[0] ** 2).T),
}
out = dict(d=d, runs=[])
for inp, (X, g, floor, A_true) in inputs.items():
    rms = float(np.sqrt(np.mean(X ** 2)))
    for eps in EPS:
        sig = None
        if eps:
            ks0 = rs.KineticSpace(X, t, 6, p0=INITIAL_POPULATIONS, max_rows=8000)
            sig = max(ks0.sigma, eps * rms)
        r = rs.resolve(
            X, t, n=6, p0=INITIAL_POPULATIONS, g=g, g_floor=floor, n_random=0,
            max_rows=8000, seed=0, sigma=sig,
        )
        perm, _, _ = lr.match(A_true.T, r["A"].T)
        order = [j for j in range(6) if j not in list(perm)] + list(perm)
        K = r["K"][np.ix_(order, order)]
        k = np.array([K[j + 1, j] for j in range(5)])
        lg = np.log(np.where(k > 0, k_true / np.where(k > 0, k, 1), np.inf))
        e = float(min(100 * (np.exp(np.sqrt(np.mean(lg ** 2))) - 1), 1e4))
        matched_initial = INITIAL_POPULATIONS[order]
        P = np.array([expm(K * x) @ matched_initial for x in tf]).T
        mw = float(100 * np.mean(0.5 * np.abs(P - Pt).sum(0)))
        out["runs"].append(dict(input=inp, eps=eps, sigma=float(r["sigma"]), sigma_rel=float(r["sigma"] / rms),
                                lifetime_err_pct=e, wrong_state_pct=mw, alpha=float(r.get("alpha", np.nan)),
                                initial_populations=matched_initial.tolist()))
        print(d, inp, eps, f"sigma/rms {r['sigma'] / rms:.2e}  e {e:.1f}%  m {mw:.2f}%", flush=True)
os.makedirs("paper/planning/errorfree_relaxed", exist_ok=True)
json.dump(out, open(f"paper/planning/errorfree_relaxed/{d:.1f}{os.environ.get('TAG', '')}.json", "w"), indent=1)
