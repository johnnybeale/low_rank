#!/usr/bin/env python3
"""Which input works best with realistic (donor) errors?

TtCarH, 30 % activation, 28 delays, Wilson model at d with the measured errors
of a real PDB dataset at d (sweep.simulate_data, noise="donor"; replicate k uses donor
k % 3). The same noisy data are analysed as
  FoFo maps          (|F_t| - |F_dark|) with dark phases, 6 A cofactor mask (as the grids)
  amplitudes dF      French-Wilson |F_t| - |F_dark| per reflection (no phases, no map)
  intensities dI     raw I_t - I_dark per reflection
  dI / sigma         the same, each reflection divided by sigma(dI)
  FoFo maps, q-weighted   FoFo maps with a per-reflection weight fixed across delays,
                     q = 1 / (1 + s2/<s2> + 0.05 <dF2>_t/<<dF2>>)   (Ursby-Bourgeois / Ren;
                     s = sigma(dF), <dF2>_t averaged over delays so the data stay linear)
  dF / sigma         amplitudes divided by sigma(dF)
Error-free data are run once per resolution for reference.
resolve() runs without the random feasible-set search (n_random=0): it only feeds the
spread (unreliable with 6 states) and changes neither the lifetimes (global fit) nor the
point estimate here (checked at 3.0 A: identical; 0 s instead of ~1 h per run).

Run:  python inputs_check.py [--res 1.0 1.5 2.0 2.5 3.0] [--seeds 0 1 2] [--jobs 3]
      -> inputs_check/<model>/<d>_<seed>.json (resumable), inputs_check/<model>/summary.csv
      python inputs_check.py --job N      one task of the full design (SLURM array element;
                                           see ../ra_inputs_check/); --list prints the design
Output directory: $INPUTS_OUT/$CARH_B_MODEL (default inputs_check/uniform).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Final

os.environ.setdefault("F_ACT", "0.3")
os.environ.setdefault("DARK_START", "1")
os.environ.setdefault("STATE_SET", "states_clean")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np  # noqa: E402
from pdb_modelling.wilson import BModel  # noqa: E402
from pdb_modelling.wilson.settings import BANDS  # noqa: E402

B_MODEL: Final = BModel(os.environ.get("CARH_B_MODEL", BModel.UNIFORM))
OUT = os.path.join(os.environ.get("INPUTS_OUT", os.path.join(HERE, "inputs_check")), B_MODEL.value)
RES = list(BANDS)
N_REP = 10
# full design: per resolution the error-free reference (seed -1) and N_REP noisy replicates
# (seed k: donor k % 3, independent noise); expensive (high-resolution) tasks first
DESIGN = [(d, s) for d in RES for s in [-1] + list(range(N_REP))]
STEPS = ["dark→I1", "I1→I2", "I2→I3", "I3→I4", "I4→I5"]
INPUTS = ["FoFo maps", "amplitudes dF", "intensities dI", "dI / sigma", "FoFo maps, q-weighted", "dF / sigma"]


def task(d, seed, only=None):
    import sweep
    noisy = seed >= 0
    D = sweep.simulate_data(
        dict(n_delays=28, f=0.3, dmin=d, noise="donor" if noisy else False, b_model=B_MODEL.value),
        max(seed, 0),
    )
    path = os.path.join(OUT, f"{d:.1f}_{seed}.json")
    res = json.load(open(path)) if os.path.exists(path) else \
        dict(d=d, seed=seed, donor=D["extra"].get("donor", "none"), n_reflections=len(D["hkl"]),
             b_model=D["extra"]["b_model"], b_parameter=D["extra"]["b_parameter"], inputs={})
    analyse_inputs(D, d, max(seed, 0), res, lambda lab: (only is None or lab in only) and lab not in res["inputs"])
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(path, "w"), indent=1)
    return res


def data_quality(D):
    """Signal and noise of a simulated series: Riso light vs dark (error-free, at the delay of
    largest change), Riso of two independent dark measurements (noise only), and the total
    chi = sqrt(sum over delays and reflections of (dI / sigma(dI))^2)."""
    Fd, Ft = np.abs(D["Fd"]), np.abs(D["Ft"])
    ri = lambda a, b: np.sum(np.abs(a - b), -1) / np.sum(b, -1)
    q = dict(riso_signal=float(ri(Ft, Fd).max()))
    if D["noise"]:
        q["riso_noise"] = float(ri(D["Fd_obs2"], D["Fd_obs"]))
        q["riso_obs_max"] = float(ri(D["Ft_obs"], D["Fd_obs"]).max())
        dI = Ft ** 2 - Fd ** 2
        q["chi_total"] = float(np.sqrt(np.sum(dI ** 2 / (D["sigI_d"] ** 2 + D["sigI_t"] ** 2))))
    return q


def analyse_inputs(D, d, seed, res, want):
    """Run resolve() on the inputs for which want(label) is true; results into res["inputs"]."""
    import analyse as an, lowrank as lr, populations as pop, resolve as rs
    hkl, Fs, cell, sg, t, Pkin, Ft, Fd = (D[k] for k in ("hkl", "Fs", "cell", "sg", "t", "Pkin", "Ft", "Fd"))
    if D["noise"]:
        Fd_o, Ft_o, Id_o, It_o = D["Fd_obs"], D["Ft_obs"], D["Id_obs"], D["It_obs"]
        sdI = np.sqrt(D["sigI_d"] ** 2 + np.mean(D["sigI_t"] ** 2, 0))       # per reflection
        sdF = np.sqrt(D["sigF_d"] ** 2 + np.mean(D["sigF_t"] ** 2, 0))
    else:
        Fd_o, Ft_o = np.abs(Fd), np.abs(Ft)
        Id_o, It_o = Fd_o ** 2, Ft_o ** 2
        sdI = np.ones_like(Id_o)
        sdF = np.ones_like(Fd_o)
    tau_true = np.array(sorted([pop.TAU_FORM] + list(pop.LIFETIMES)))
    cc = lambda a, b: float(np.corrcoef(a, b)[0, 1])

    def score(label, X, g, A_true, floor):
        if not want(label):
            return
        try:
            r = rs.resolve(X, t, n=6, p0=np.eye(6)[0], g=g, g_floor=floor, n_random=0, max_rows=8000,
                           seed=seed)
        except Exception as e:  # noqa: BLE001
            res["inputs"][label] = dict(status="failed", error=repr(e))
            return
        tau = np.array(sorted(1 / r["rates"]))
        perm, _, _ = lr.match(A_true.T, r["A"].T)
        rest = [j for j in range(6) if j not in list(perm)]
        P = np.vstack([r["P"][rest], r["P"][perm]])
        res["inputs"][label] = dict(
            status="ok", lifetime_err_pct=(100 * (tau - tau_true) / tau_true).tolist(),
            worst=float(100 * (10 ** np.max(np.abs(np.log10(tau / tau_true))) - 1)),
            pop_err=float(np.abs(P - Pkin).max()),
            diff_cc=[cc(r["A"][:, perm[i]], A_true[:, i]) for i in range(5)],
            rank_gd=int(lr.estimate_rank(X)), lof=float(r["lof"]))

    an.SPACING = d / 3
    size = [int(np.ceil(p / an.SPACING / 2) * 2) for p in (cell.a, cell.b, cell.c)]
    m = an.make_masks(size, cell)["cofactor"]
    ph = np.exp(1j * np.angle(Fd))
    rho = np.array([an.to_map(hkl, F, cell, sg, size)[m] for F in Fs])
    if want("FoFo maps"):
        X = np.array([an.to_map(hkl, dd * ph, cell, sg, size)[m] for dd in (Ft_o - Fd_o)]).T
        score("FoFo maps", X, rho[0], (rho[1:] - rho[0]).T, 1.2 * rho[0].min())
        del X
    dF = Ft_o - Fd_o
    ms = np.mean(dF ** 2, 0)
    q = 1 / (1 + sdF ** 2 / np.mean(sdF ** 2) + 0.05 * ms / np.mean(ms))
    res["q_weight"] = dict(mean=float(q.mean()), min=float(q.min()))
    if want("FoFo maps, q-weighted"):
        Xq = np.array([an.to_map(hkl, q * dd * ph, cell, sg, size)[m] for dd in dF]).T
        Aq = np.array([an.to_map(hkl, q * (np.abs(F) - np.abs(Fs[0])) * ph, cell, sg, size)[m] for F in Fs[1:]]).T
        score("FoFo maps, q-weighted", Xq, rho[0], Aq, 1.2 * rho[0].min())
        del Xq, Aq
    Fa = np.abs(Fs)
    score("amplitudes dF", (Ft_o - Fd_o).T, Fd_o, (Fa[1:] - Fa[0]).T, 0.0)
    Is = Fa ** 2
    score("intensities dI", (It_o - Id_o).T, np.clip(Id_o, 0, None), (Is[1:] - Is[0]).T, 0.0)
    w = 1 / sdI
    score("dI / sigma", ((It_o - Id_o) * w).T, np.clip(Id_o, 0, None) * w, ((Is[1:] - Is[0]) * w).T, 0.0)
    wF = 1 / sdF
    score("dF / sigma", (dF * wF).T, Fd_o * wF, ((Fa[1:] - Fa[0]) * wF).T, 0.0)


def summarise():
    rows = []
    for p in sorted(glob.glob(os.path.join(OUT, "*.json"))):
        r = json.load(open(p))
        for lab, v in r["inputs"].items():
            row = dict(d=r["d"], seed=r["seed"], donor=r["donor"], input=lab, status=v["status"],
                       b_model=r["b_model"], b_parameter=r["b_parameter"])
            if v["status"] == "ok":
                row.update(worst_lifetime_err_pct=round(v["worst"], 2), pop_err=round(v["pop_err"], 3),
                           diff_cc_min=round(min(v["diff_cc"]), 3), rank_gd=v["rank_gd"], lof=round(v["lof"], 3),
                           **{f"err_{s}": round(e, 1) for s, e in zip(STEPS, v["lifetime_err_pct"])})
            rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("d", "seed", "donor", "input", "status"), k))
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{'d':>4} {'seed':>4} {'donor':>5}  " + "  ".join(f"{i:>22}" for i in INPUTS))
    for p in sorted(glob.glob(os.path.join(OUT, "*.json")), key=lambda p: (float(os.path.basename(p).split("_")[0]),
                                                                          int(p.rsplit("_", 1)[1][:-5]))):
        r = json.load(open(p))
        cells = []
        for i in INPUTS:
            v = r["inputs"].get(i, {})
            cells.append(f"{v['worst']:7.1f}% p{v['pop_err']:.2f} cc{min(v['diff_cc']):.2f}" if v.get("status") == "ok"
                         else f"{'failed':>22}")
        print(f"{r['d']:4.1f} {r['seed']:4d} {r['donor']:>5}  " + "  ".join(f"{c:>22}" for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=float, nargs="*", default=RES)
    ap.add_argument("--seeds", type=int, nargs="*", default=[-1, 0, 1, 2], help="-1 = error-free reference")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--only", nargs="*", help="compute only these inputs, adding them to existing results")
    ap.add_argument("--job", type=int, help="run task N of DESIGN (SLURM array element) and exit")
    ap.add_argument("--list", action="store_true", help="print DESIGN")
    a = ap.parse_args()
    if a.list:
        for i, (d, s) in enumerate(DESIGN):
            print(i, d, s)
        return
    if a.job is not None:
        d, s = DESIGN[a.job]
        path = os.path.join(OUT, f"{d:.1f}_{s}.json")
        if os.path.exists(path) and not a.only and len(json.load(open(path))["inputs"]) == len(INPUTS):
            print(f"task {a.job} ({d} A, seed {s}) already done")
            return
        print(f"task {a.job}: {d} A, seed {s}", flush=True)
        task(d, s, a.only)
        return
    if not a.summary:
        todo = [(d, s) for d in a.res for s in a.seeds
                if a.only or not os.path.exists(os.path.join(OUT, f"{d:.1f}_{s}.json"))]
        todo.sort(key=lambda x: -x[0])          # cheap (low resolution) first
        print(f"{len(todo)} tasks", flush=True)
        with ProcessPoolExecutor(a.jobs) as ex:
            futs = {ex.submit(task, d, s, a.only): (d, s) for d, s in todo}
            for fu in as_completed(futs):
                d, s = futs[fu]
                try:
                    fu.result()
                    print(f"done {d} seed {s}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"FAILED {d} seed {s}: {e!r}", flush=True)
    summarise()


if __name__ == "__main__":
    main()
