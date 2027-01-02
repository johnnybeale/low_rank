#!/usr/bin/env python3
"""Occupancy, number of delays and data quality: TtCarH grids with donor errors.

Same simulation and analysis as inputs_check.py (Wilson model at d with the measured
errors of real PDB datasets; seed k uses donor k % 3), but only the two inputs that work
with realistic errors: q-weighted FoFo maps and dF / sigma. Grids (defaults f = 0.3,
28 delays, noise level k = 1):
  occupancy    f = 5-100 %                    x d = 1.0-3.0 A
  delays       6-40 delays (100 ps - 100 ms)  x d
  noise        k = 0.5-8 (every sigma x k, ~k^2 fewer photons; same noise draws, scaled) x d
  occ_noise    f x k at 2.0 A
Fixed beamtime (--grid beamtime, separate design): total budget b patterns, in units of
N_ref = the number of patterns that gives one dataset the donor quality (k = 1), collected
interleaved dark:light 1:1. The dark pools half of all patterns, each of the n delays gets
b / (2n), and sigma ~ 1/sqrt(patterns), so k_dark = sqrt(2/b), k_light = sqrt(2n/b).
  beamtime     b = 4-256 N_ref x n = 8-80 delays x d, f = 0.3
Points shared by several grids are run once. Each point: 10 noisy replicates, plus an
error-free reference (seed -1) for the occupancy and delay grids. Every result records the
data quality: Riso light vs dark (signal), Riso dark vs dark (noise only), total chi.

Run:  python grid_check.py [--grid beamtime] --list   points (array index -> parameters)
      python grid_check.py --job N                 one point, all its seeds (SLURM array)
      python grid_check.py --job N --seeds 0       quick test
Output: $GRID_OUT/$CARH_B_MODEL/<point>/<seed>.json (default grid_check/uniform). A rerun skips finished
seeds and redoes only inputs that are missing or failed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("F_ACT", "0.3")
os.environ.setdefault("DARK_START", "1")
os.environ.setdefault("STATE_SET", "states_clean")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import inputs_check as ic  # noqa: E402

OUT = os.path.join(os.environ.get("GRID_OUT", os.path.join(HERE, "grid_check")), ic.B_MODEL.value)
RES = ic.RES
OCC = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.00]
DELAYS = [6, 8, 10, 14, 20, 28, 40]
NOISE = [0.5, 1, 2, 3, 4, 6, 8]
OCC_NOISE = dict(d=2.0, f=[0.05, 0.10, 0.20, 0.30, 0.50, 1.00], k=[0.5, 1, 2, 4, 6, 8])
N_REP = 10
INPUTS = ["FoFo maps, q-weighted", "dF / sigma"]
BASE = dict(f=0.30, n=28, k=1.0)
BUDGETS = [4, 8, 16, 32, 64, 128, 256]          # total patterns / N_ref
BT_DELAYS = [8, 10, 14, 20, 28, 40, 60, 80]


def key(p):
    if "b" in p:
        return f"d{p['d']:.1f}_f{p['f']:.2f}_n{p['n']:d}_b{p['b']:g}"
    return f"d{p['d']:.1f}_f{p['f']:.2f}_n{p['n']:d}_k{p['k']:g}"


def design_beamtime():
    """Fixed total beamtime, interleaved dark:light 1:1 (expensive points first)."""
    pts = [dict(BASE, d=d, n=n, b=b, k=(2 * n / b) ** 0.5, kd=(2 / b) ** 0.5, grids=["beamtime"], ref=False)
           for d in RES for b in BUDGETS for n in BT_DELAYS]
    return sorted(pts, key=lambda p: (p["d"], -p["n"], p["b"]))


def design():
    """Unique grid points (expensive, high-resolution first), each with the grids it belongs to."""
    pts = {}

    def add(grid, ref, **kw):
        p = dict(BASE, **kw)
        p = pts.setdefault(key(p), dict(p, grids=[], ref=False))
        p["grids"].append(grid)
        p["ref"] |= ref

    for d in RES:
        for f in OCC:
            add("occupancy", True, d=d, f=f)
        for n in DELAYS:
            add("delays", True, d=d, n=n)
        for k in NOISE:
            add("noise", False, d=d, k=float(k))
    for f in OCC_NOISE["f"]:
        for k in OCC_NOISE["k"]:
            add("occ_noise", False, d=OCC_NOISE["d"], f=f, k=float(k))
    return sorted(pts.values(), key=lambda p: (p["d"], -p["n"], key(p)))


def run_seed(p, seed):
    import sweep
    path = os.path.join(OUT, key(p), f"{seed}.json")
    old = json.load(open(path)) if os.path.exists(path) else None
    # done = every input present and ok; otherwise (re)run only the missing or failed inputs
    todo = [lab for lab in INPUTS if old is None or old["inputs"].get(lab, {}).get("status") != "ok"]
    if not todo:
        return
    t0 = time.time()
    noisy = seed >= 0
    D = sweep.simulate_data(dict(n_delays=p["n"], f=p["f"], dmin=p["d"], noise="donor" if noisy else False,
                                 noise_scale=p["k"], noise_scale_dark=p.get("kd", p["k"]),
                                 b_model=ic.B_MODEL.value), max(seed, 0))
    res = dict(point=key(p), d=p["d"], f=p["f"], n_delays=p["n"], noise_scale=p["k"] if noisy else 0.0,
               noise_scale_dark=p.get("kd", p["k"]) if noisy else 0.0, budget=p.get("b"),
               seed=seed, donor=D["extra"].get("donor", "none"), n_reflections=len(D["hkl"]),
               b_model=D["extra"]["b_model"], b_parameter=D["extra"]["b_parameter"],
               quality=ic.data_quality(D), inputs={k: v for k, v in (old or {}).get("inputs", {}).items()
                                                   if k not in todo})
    ic.analyse_inputs(D, p["d"], max(seed, 0), res, lambda lab: lab in todo)
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(res, open(path, "w"), indent=1)
    w = {k: f"{v['worst']:.1f}%" if v["status"] == "ok" else "failed" for k, v in res["inputs"].items()}
    print(f"{key(p)} seed {seed}: {w}  Riso signal {res['quality']['riso_signal']:.3f} "
          f"noise {res['quality'].get('riso_noise', 0):.3f}  {res['seconds']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", choices=["main", "beamtime"], default="main")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--job", type=int)
    ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    pts = design() if a.grid == "main" else design_beamtime()
    if a.list or a.job is None:
        for i, p in enumerate(pts):
            print(i, key(p), ",".join(p["grids"]), "+ref" if p["ref"] else "")
        print(f"{len(pts)} points")
        return
    p = pts[a.job]
    seeds = a.seeds if a.seeds is not None else ([-1] if p["ref"] else []) + list(range(N_REP))
    print(f"point {a.job}: {key(p)} ({','.join(p['grids'])}), seeds {seeds}", flush=True)
    for s in seeds:
        run_seed(p, s)


if __name__ == "__main__":
    main()
