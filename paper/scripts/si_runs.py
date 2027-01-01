"""Full output of the TtCarH runs for the SI per-input figures.

Same simulation and analysis as pdb_modelling/inputs_check.py (b = 30 %, 28 delays, PDB-median
crystal, donor errors; seed -1 = error-free reference), but keeps what the stored inputs_check
results do not: the recovered rate matrix K, initial vector p0 and populations P (states ordered
dark*, I1..I5 by matching the recovered signals to the truth), the lifetimes, the signal CC, LOF and
rank estimate.  One task = one (resolution, seed), all six inputs on the same simulated data.

Usage (from the repository root or anywhere):
  python paper/scripts/si_runs.py OUTDIR D SEED [INPUT ...]     one task
  python paper/scripts/si_runs.py OUTDIR --job N                 task N of DESIGN (SLURM array)
  python paper/scripts/si_runs.py OUTDIR --list                  print DESIGN
INPUT: fofo qfofo dF dF_sigma dI dI_sigma (default: all).  -> OUTDIR/<input>_<d>_<seed>.npz
Finished (input, d, seed) files are skipped, so a rerun only does what is missing.
"""
from __future__ import annotations

import os
import sys
from typing import Final

os.environ.setdefault("F_ACT", "0.3")
os.environ.setdefault("DARK_START", "1")
os.environ.setdefault("STATE_SET", "states_clean")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "pdb_modelling"))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

INITIAL_POPULATIONS: Final = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
RES = [1.0, 1.5, 2.0, 2.5, 3.0]
SEEDS = [-1] + list(range(10))
INPUTS = ["fofo", "qfofo", "dF", "dF_sigma", "dI", "dI_sigma"]
DESIGN = [(d, s) for d in RES for s in SEEDS]          # 55 tasks; expensive (1.0 A) first


def run_task(out, d, seed, inputs=INPUTS):
    import sweep, analyse as an, populations as pop, resolve as rs, lowrank as lr
    todo = [i for i in inputs if not os.path.exists(os.path.join(out, f"{i}_{d:.1f}_{seed}.npz"))]
    if not todo:
        print(f"{d} A seed {seed}: done", flush=True)
        return
    os.makedirs(out, exist_ok=True)
    noisy = seed >= 0
    D = sweep.simulate_data(dict(n_delays=28, f=0.3, dmin=d, noise="donor" if noisy else False), max(seed, 0))
    hkl, Fs, cell, sg, t, Pkin, Fd = (D[k] for k in ("hkl", "Fs", "cell", "sg", "t", "Pkin", "Fd"))
    if noisy:
        Fd_o, Ft_o, Id_o, It_o = D["Fd_obs"], D["Ft_obs"], D["Id_obs"], D["It_obs"]
        sdI = np.sqrt(D["sigI_d"] ** 2 + np.mean(D["sigI_t"] ** 2, 0))
        sdF = np.sqrt(D["sigF_d"] ** 2 + np.mean(D["sigF_t"] ** 2, 0))
    else:
        Fd_o, Ft_o = np.abs(Fd), np.abs(D["Ft"])
        Id_o, It_o = Fd_o ** 2, Ft_o ** 2
        sdI = sdF = np.ones_like(Fd_o)
    tau_true = np.array(sorted([pop.TAU_FORM] + list(pop.LIFETIMES)))
    Fa = np.abs(Fs)
    Is = Fa ** 2
    dF = Ft_o - Fd_o
    if {"fofo", "qfofo"} & set(todo):
        an.SPACING = d / 3
        size = [int(np.ceil(p / an.SPACING / 2) * 2) for p in (cell.a, cell.b, cell.c)]
        m = an.make_masks(size, cell)["cofactor"]
        ph = np.exp(1j * np.angle(Fd))
        rho = np.array([an.to_map(hkl, F, cell, sg, size)[m] for F in Fs])

    for inp in todo:
        path = os.path.join(out, f"{inp}_{d:.1f}_{seed}.npz")
        if inp in ("fofo", "qfofo"):
            if inp == "fofo":
                w = np.ones_like(dF[0])
                A_true = (rho[1:] - rho[0]).T
            else:
                ms = np.mean(dF ** 2, 0)
                w = 1 / (1 + sdF ** 2 / np.mean(sdF ** 2) + 0.05 * ms / np.mean(ms))
                A_true = np.array([an.to_map(hkl, w * (np.abs(F) - np.abs(Fs[0])) * ph, cell, sg, size)[m]
                                   for F in Fs[1:]]).T
            X = np.array([an.to_map(hkl, w * dd * ph, cell, sg, size)[m] for dd in dF]).T
            g, floor = rho[0], 1.2 * rho[0].min()
        else:
            w = {"dF": 1, "dF_sigma": 1 / sdF, "dI": 1, "dI_sigma": 1 / sdI}[inp]
            if inp.startswith("dF"):
                X, g, A_true = (dF * w).T, Fd_o * w, ((Fa[1:] - Fa[0]) * w).T
            else:
                X, g, A_true = ((It_o - Id_o) * w).T, np.clip(Id_o, 0, None) * w, ((Is[1:] - Is[0]) * w).T
            floor = 0.0
        try:
            r = rs.resolve(
                X, t, n=len(INITIAL_POPULATIONS), p0=INITIAL_POPULATIONS, g=g, g_floor=floor,
                n_random=0, max_rows=8000, seed=max(seed, 0),
            )
        except Exception as e:  # noqa: BLE001
            np.savez(path, failed=True, error=repr(e))
            print(f"{inp} {d} A seed {seed}: failed {e!r}", flush=True)
            continue
        perm, _, _ = lr.match(A_true.T, r["A"].T)
        rest = [j for j in range(6) if j not in list(perm)]
        order = rest + list(perm)                       # dark*, I1..I5
        P = r["P"][order]
        K = r["K"][np.ix_(order, order)]
        cc = [float(np.corrcoef(r["A"][:, perm[i]], A_true[:, i])[0, 1]) for i in range(5)]
        tau = np.sort(1 / r["rates"])
        np.savez(path, failed=False, t=t, P=P, Pkin=Pkin, K=K, p0=INITIAL_POPULATIONS[order],
                 tau=tau, tau_true=tau_true, cc=cc,
                 lof=r["lof"], rank=lr.estimate_rank(X), donor=str(D.get("donor", "")))
        worst = 100 * (10 ** np.max(np.abs(np.log10(tau / tau_true))) - 1)
        print(f"{inp} {d} A seed {seed}: worst {worst:.1f}%  pop {np.abs(P - Pkin).max():.3f}", flush=True)


def main():
    a = sys.argv[1:]
    out = a[0]
    if a[1:2] == ["--list"]:
        for i, (d, s) in enumerate(DESIGN):
            print(i, d, s)
    elif a[1:2] == ["--job"]:
        d, s = DESIGN[int(a[2])]
        print(f"task {a[2]}: {d} A, seed {s}", flush=True)
        run_task(out, d, s)
    else:
        run_task(out, float(a[1]), int(a[2]), a[3:] or INPUTS)


if __name__ == "__main__":
    main()
