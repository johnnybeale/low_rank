"""Benchmark the kinetically constrained resolution (resolve.py) against the
earlier target fit and NMF on the baseline and stress cases.

Run:  .venv/bin/python bench_resolve.py -> results/resolve_bench.json, figures/resolve_bench.png
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import datasets as ds
import lowrank as lr
import resolve as rs

SEEDS = range(2)
G450 = (450, 35, 1.0)


def rev(kb):
    return lr.K_from_edges(3, [(0, 1, 1.0), (1, 0, kb), (1, 2, 0.05)])


def dispersive_P(sig, seed):
    rng = np.random.default_rng(100 + seed)
    k1 = np.exp(rng.normal(0, sig, 400)) if sig > 0 else np.ones(1)
    return np.mean([lr.populations(lr.linear_K([k, 0.05]), [1, 0, 0], ds.T) for k in k1], 0)


# name -> (builder(seed) -> (X, truth), kwargs for resolve, estimate n?)
CASES = {
    "D1 chain": (lambda s: ds.d1_linear3(seed=s), {}, False),
    "D2 parallel": (lambda s: ds.d2_parallel4(seed=s), {}, False),
    "D3 photocycle": (lambda s: ds.d3_photocycle4(seed=s), {}, False),
    "S1 D3, 3% noise": (lambda s: ds.d3_photocycle4(noise=0.03, seed=s), {}, False),
    "S1 D3, 10% noise": (lambda s: ds.d3_photocycle4(noise=0.1, seed=s), {}, False),
    "S1 D3, 30% noise": (lambda s: ds.d3_photocycle4(noise=0.3, seed=s), {}, False),
    "S4 window 10 ps": (lambda s: ds.d1_linear3(seed=s, t=np.logspace(-2, 1, 120)), {}, False),
    "S4 window 3 ps": (lambda s: ds.d1_linear3(seed=s, t=np.logspace(-2, np.log10(3), 120)), {}, False),
    "S5 reversible k21=0.3": (lambda s: ds.make(rev(0.3), [1, 0, 0], [450, 530, 610], seed=s), {}, False),
    "S5 reversible k21=1": (lambda s: ds.make(rev(1.0), [1, 0, 0], [450, 530, 610], seed=s), {}, False),
    "S5 reversible k21=3": (lambda s: ds.make(rev(3.0), [1, 0, 0], [450, 530, 610], seed=s), {}, False),
    "S6 dispersive σ=1": (lambda s: ds.make(lr.linear_K([1, .05]), [1, 0, 0], [450, 530, 610], seed=s,
                                             P=dispersive_P(1.0, s)), {}, False),
    "S6 dispersive σ=2": (lambda s: ds.make(lr.linear_K([1, .05]), [1, 0, 0], [450, 530, 610], seed=s,
                                             P=dispersive_P(2.0, s)), {}, False),
    "S7 difference D3": (lambda s: ds.d3_photocycle4(seed=s, ground=G450), {"g": True}, False),
    "S7 difference D1": (lambda s: ds.d1_linear3(seed=s, ground=(500, 40, 1.0)), {"g": True}, False),
    "S8 6 nm, k2/k1=0.95, n est.": (lambda s: ds.make(lr.linear_K([1, .95]), [1, 0, 0], [524, 530, 536],
                                                      noise=0.03, seed=s), {}, True),
    "S8 12 nm, k2/k1=0.8, n est.": (lambda s: ds.make(lr.linear_K([1, .8]), [1, 0, 0], [518, 530, 542],
                                                      noise=0.03, seed=s), {}, True),
    "S8 25 nm, k2/k1=0.5, n est.": (lambda s: ds.make(lr.linear_K([1, .5]), [1, 0, 0], [505, 530, 555],
                                                      noise=0.03, seed=s), {}, True),
}


def run(args):
    name, seed = args
    build, kw, est_n = CASES[name]
    X, tr = build(seed)
    n_true = tr["K"].shape[0]
    n = lr.estimate_rank(X) if est_n else n_true
    p0 = tr["p0"] if n == n_true else np.eye(n)[0]
    g = None
    if kw.get("g"):
        c, w, a = (500, 40, 1.0) if "D1" in name else G450
        g = lr.gaussian_spectra(tr["wl"], [c], w, a)[:, 0]
    out = dict(case=name, seed=seed, n_used=int(n), n_true=n_true)
    # earlier methods
    parallel = "parallel" in name
    try:
        r = (lr.target_fit(X, tr["t"], lr.parallel_K, n - 1, p0) if parallel
             else lr.chain_fit_nonneg(X, tr["t"], p0))
        out["Target fit"] = lr.score(tr, r["A"], r["P"])["err_A"]
    except Exception as e:  # noqa: BLE001
        out["Target fit"] = 1.0
    m = lr.nmf(X, n, restarts=5)
    out["NMF"] = lr.score(tr, m["A"], m["P"])["err_A"]
    # new method
    r = rs.resolve(X, tr["t"], n=n, p0=p0, g=g, n_random=40, seed=seed)
    out["Constrained kinetic"] = lr.score(tr, r["A"], r["P"])["err_A"]
    best_in_set = min(lr.score(tr, s["A"], s["P"])["err_A"] for s in r["solutions"])
    out.update(band=rs.band_width(r), coverage=rs.coverage(r, tr) if n == n_true else 0.0,
               n_topologies=r["n_topologies"], n_solutions=r["n_solutions"],
               best_in_set=best_in_set, alpha=r["alpha"], lof=r["lof"], spread=r["spread"],
               rate_ranges={f"{i + 1}->{j + 1}": v for (i, j), v in rs.rate_constant_ranges(r).items()})
    return out


METHODS = {"NMF": "#eb6834", "Target fit": "#8a8a85", "Constrained kinetic": "#2a78d6"}


def plot(rows):
    names = list(CASES)
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(names) + 1.6))
    y = np.arange(len(names))[::-1]
    for (m, col), dy in zip(METHODS.items(), (-0.18, 0, 0.18)):
        v = np.array([np.mean([r[m] for r in rows if r["case"] == nm]) for nm in names])
        ax.scatter(np.clip(v, 1e-3, None), y + dy, s=42 if m == "Constrained kinetic" else 30,
                   color=col, label=m, zorder=3, edgecolor="white", linewidth=0.8)
    # ambiguity flag: feasible set holds more than one topology / wide band
    for yi, nm in zip(y, names):
        rr = [r for r in rows if r["case"] == nm]
        band = np.mean([r["spread"] for r in rr])
        lof = np.mean([r["lof"] for r in rr])
        flag = (f"model inadequate · LOF {lof:.2f}" if lof >= rs.LOF_TOL
                else f"ambiguous · feasible spread {band:.2f}" if band > rs.SPREAD_TOL else "")
        ax.text(1.03, yi, flag, fontsize=8, color="#2a78d6", va="center",
                transform=ax.get_yaxis_transform())
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1.2)
    ax.axvline(0.05, color="0.6", lw=0.8, ls=":")
    ax.set_yticks(y, names, fontsize=9)
    ax.set_xlabel("spectral error of the point estimate (relative L2, log scale; lower is better)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="0.93", which="both")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.subplots_adjust(right=0.78)
    fig.savefig("figures/resolve_bench.png", dpi=130)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    jobs = [(nm, s) for nm in CASES for s in SEEDS]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(run, jobs))
    json.dump(rows, open("results/resolve_bench.json", "w"), indent=1, default=float)
    plot(rows)
    for nm in CASES:
        rr = [r for r in rows if r["case"] == nm]
        f = lambda k: np.mean([r[k] for r in rr])
        print(f"{nm:30s} n {rr[0]['n_used']}/{rr[0]['n_true']}  NMF {f('NMF'):.3f}  TF {f('Target fit'):.3f}  "
              f"NEW {f('Constrained kinetic'):.3f}  band {f('band'):.3f}  cover {f('coverage'):.2f}  "
              f"topol {[r['n_topologies'] for r in rr]}  best-in-set {f('best_in_set'):.3f}  alpha {f('alpha'):.2f}  lof {f('lof'):.3f}  spread {f('spread'):.3f}")
        print(f"{'':30s} rates {rr[0]['rate_ranges']}")
