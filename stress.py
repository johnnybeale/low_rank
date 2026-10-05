"""Stress tests: where do the methods break?

S1 noise level              D3, sigma = 0.1% ... 30% of max|X|
S2 spectral overlap         D1, band spacing 100 ... 8 nm (width 30 nm)
S3 rate separation          D1, k2/k1 = 0.01 ... 0.9
S4 time window              D1, last delay 1000 ... 3 ps (slow tau = 20 ps)
S5 wrong model (reversible) true 1<->2->3, back rate 0 ... 3 /ps, fitted as a chain
S6 dispersive kinetics      first step rate log-normal, sigma_ln 0 ... 2
S8 overlap x rate grid    D1, band spacing x k2/k1 at 3% noise
S7 difference data          D3 as light-minus-dark with a ground-state bleach

Run:  .venv/bin/python stress.py  -> results/stress.json, figures/stress_*.png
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

SEEDS = range(3)


def rate_err(found, true):
    f, t = np.sort(found), np.sort(true)
    return float(np.max(np.abs(f - t) / t))


def evaluate(X, tr, true_rates=None, draft=False, chain=True):
    n = tr["K"].shape[0]
    out = {}
    if chain:
        r = lr.chain_fit_nonneg(X, tr["t"], tr["p0"])
    else:
        r = lr.target_fit(X, tr["t"], lr.parallel_K, n - 1, tr["p0"])
    out["Target fit"] = dict(**lr.score(tr, r["A"], r["P"]), resid=r["resid"],
                             rate_err=None if true_rates is None else rate_err(r["rates"], true_rates))
    m = lr.nmf(X, n, restarts=5)
    out["NMF"] = dict(**lr.score(tr, m["A"], m["P"]), resid=m["resid"])
    if draft:
        d = lr.paper_svd_recipe(X, tr["t"], n)
        out["Draft recipe"] = dict(**lr.score(tr, d["A"], d["P"]),
                                   resid=lr.rel_resid(X, d["A"] @ d["P"]))
    noise_resid = np.linalg.norm(X - tr["X0"]) / np.linalg.norm(X)
    return out, dict(rank_gd=lr.estimate_rank(X), rank_sigma=lr.estimate_rank(X, tr["sigma"]),
                     noise_resid=float(noise_resid))


# ---- the experiments: each job returns (experiment, x, seed, results, extra) ----
def s1(noise, seed):
    X, tr = ds.d3_photocycle4(noise=noise, seed=seed)
    return evaluate(X, tr, [5.0, 0.3, 0.01], draft=True)


def s2(spacing, seed):
    X, tr = ds.make(lr.linear_K([1.0, 0.05]), [1, 0, 0],
                    [530 - spacing, 530, 530 + spacing], seed=seed)
    return evaluate(X, tr, [1.0, 0.05])


def s3(ratio, seed):
    rates = [1.0, ratio]
    X, tr = ds.make(lr.linear_K(rates), [1, 0, 0], [450, 530, 610], seed=seed)
    return evaluate(X, tr, rates)


def s4(tmax, seed):
    t = np.logspace(-2, np.log10(tmax), 120)
    X, tr = ds.d1_linear3(seed=seed, t=t)
    return evaluate(X, tr, [1.0, 0.05])


def s5(kback, seed):
    K = lr.K_from_edges(3, [(0, 1, 1.0), (1, 0, kback), (1, 2, 0.05)])
    X, tr = ds.make(K, [1, 0, 0], [450, 530, 610], seed=seed)
    return evaluate(X, tr, None)


def s6(sig, seed):
    rng = np.random.default_rng(100 + seed)
    k1 = np.exp(rng.normal(0, sig, 400)) if sig > 0 else np.ones(1)
    P = np.mean([lr.populations(lr.linear_K([k, 0.05]), [1, 0, 0], ds.T) for k in k1], 0)
    X, tr = ds.make(lr.linear_K([1.0, 0.05]), [1, 0, 0], [450, 530, 610], seed=seed, P=P)
    return evaluate(X, tr, None)


def s7(seed):
    X, tr = ds.d3_photocycle4(seed=seed, ground=(450, 35, 1.0))
    res, extra = evaluate(X, tr, [5.0, 0.3, 0.01])
    g = lr.global_fit(X, tr["t"], 3)
    sols = lr.permuted_chain_solutions(X, tr["t"], g["rates"], tr["p0"])
    cos = [lr.score(tr, r["A"], r["P"])["cos_A"] for r in sols]
    res["Target fit, true ordering"] = dict(**lr.score(tr, sols[0]["A"], sols[0]["P"]),
                                            resid=sols[0]["resid"], rate_err=rate_err(g["rates"], [5.0, 0.3, 0.01]))
    extra["ordering_cos"] = cos
    # add the (known) ground-state spectrum back: absolute, non-negative data again
    g = lr.gaussian_spectra(tr["wl"], [450], 35, 1.0)
    Xa = X + g
    tra = dict(tr, A=tr["A"] + g)
    ra = lr.chain_fit_nonneg(Xa, tr["t"], tr["p0"])
    res["Target fit, g added back"] = dict(**lr.score(tra, ra["A"], ra["P"]), resid=ra["resid"])
    ma = lr.nmf(Xa, 4, restarts=5)
    res["NMF, g added back"] = dict(**lr.score(tra, ma["A"], ma["P"]), resid=ma["resid"])
    extra["neg_fraction_of_signal"] = float(np.linalg.norm(np.clip(tr["X0"], None, 0)) / np.linalg.norm(tr["X0"]))
    return res, extra


def s8(args, seed):
    spacing, ratio = args
    rates = [1.0, ratio]
    X, tr = ds.make(lr.linear_K(rates), [1, 0, 0], [530 - spacing, 530, 530 + spacing],
                    noise=0.03, seed=seed)
    return evaluate(X, tr, rates)


GRID_SPACING = [60, 25, 12, 6]
GRID_RATIO = [0.1, 0.5, 0.8, 0.95]

SWEEPS = {
    "S1 noise": (s1, [0.001, 0.003, 0.01, 0.03, 0.1, 0.3], "noise σ (fraction of max |X|)", "log"),
    "S2 spectral overlap": (s2, [100, 60, 40, 25, 15, 8], "band spacing (nm), width 30 nm", "rev"),
    "S3 rate separation": (s3, [0.01, 0.03, 0.1, 0.3, 0.6, 0.9, 0.97, 1.0], "k₂ / k₁", "log"),
    "S4 time window": (s4, [1000, 100, 30, 10, 3], "last delay (ps); slow τ = 20 ps", "logrev"),
    "S5 reversible step": (s5, [0.0, 0.1, 0.3, 1.0, 3.0], "back rate k₂₁ (1/ps); forward k₁₂ = 1", "lin"),
    "S6 dispersive kinetics": (s6, [0.0, 0.5, 1.0, 1.5, 2.0], "σ of ln k₁ (rate spread)", "lin"),
}


def _job(args):
    name, x, seed = args
    fn = s8 if name == "S8 grid" else SWEEPS[name][0]
    res, extra = fn(x, seed)
    return dict(exp=name, x=x, seed=seed, res=res, extra=extra)


def _job7(seed):
    res, extra = s7(seed)
    return dict(exp="S7 difference data", x=None, seed=seed, res=res, extra=extra)


COLORS = {"Target fit": "#2a78d6", "NMF": "#eb6834", "Draft recipe": "#8a8a85"}


def plot(rows):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    for ax, (name, (_, xs, xlabel, scale)) in zip(axes.flat, SWEEPS.items()):
        sub = [r for r in rows if r["exp"] == name]
        methods = [m for m in COLORS if m in sub[0]["res"]]
        for m in methods:
            y = np.array([[r["res"][m]["err_A"] for r in sub if r["x"] == x] for x in xs])
            ax.errorbar(xs, y.mean(1), yerr=[y.mean(1) - y.min(1), y.max(1) - y.mean(1)],
                        color=COLORS[m], lw=2, marker="o", ms=5, capsize=0, label=m)
        if "log" in scale:
            ax.set_xscale("log")
        if "rev" in scale:
            ax.invert_xaxis()
        ax.set_ylim(0, 1.0)
        ax.axhline(0.05, color="0.6", lw=0.8, ls=":")
        ax.text(ax.get_xlim()[0], 0.06, " 5%", fontsize=7, color="0.45", va="bottom")
        ax.set_title(name, fontsize=10, loc="left")
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("spectral error (rel. L2)", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="0.92")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("Error in recovered state spectra as each assumption is stressed (mean, min–max over 3 seeds; harder → right; lower is better)",
                 fontsize=10, y=0.94)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig("figures/stress_sweeps.png", dpi=130)


def plot_grid(rows):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    panels = [("Target fit", "err_A", "Target fit: spectral error"),
              ("NMF", "err_A", "NMF: spectral error"),
              ("Target fit", "rate_err", "Target fit: max rate error"),
              (None, "rank_gd", "Rank found (Gavish–Donoho), true 3")]
    for ax, (m, key, title) in zip(axes, panels):
        get = (lambda r: r["extra"][key]) if m is None else (lambda r: r["res"][m][key])
        Z = np.array([[np.mean([get(r) for r in rows if tuple(r["x"]) == (sp, ra)])
                       for ra in GRID_RATIO] for sp in GRID_SPACING])
        if m is None:
            ax.imshow(3 - Z, cmap="Blues", aspect="auto", vmin=0, vmax=1.5)
            fmt, dark = (lambda v: f"{v:.1f}" if v % 1 else f"{v:.0f}"), (lambda v: v < 2.3)
        else:
            ax.imshow(Z, cmap="Blues", aspect="auto", vmin=0, vmax=0.6)
            fmt, dark = (lambda v: f"{100 * v:.0f}%"), (lambda v: v > 0.3)
        for i in range(len(GRID_SPACING)):
            for j in range(len(GRID_RATIO)):
                ax.text(j, i, fmt(Z[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if dark(Z[i, j]) else "black")
        ax.set_xticks(range(len(GRID_RATIO)), [str(r) for r in GRID_RATIO])
        ax.set_yticks(range(len(GRID_SPACING)), [f"{s} nm" for s in GRID_SPACING])
        ax.set_xlabel("k₂ / k₁ (closer rates →)", fontsize=9)
        ax.set_ylabel("band spacing (width 30 nm)", fontsize=9)
        ax.set_title(title, fontsize=10, loc="left")
    fig.suptitle("Overlapping spectra and close rates together, 3% noise (mean of 3 seeds; darker = worse)", fontsize=10)
    fig.tight_layout()
    fig.savefig("figures/stress_grid.png", dpi=130)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    jobs = [(name, x, seed) for name, (_, xs, _, _) in SWEEPS.items() for x in xs for seed in SEEDS]
    jobs += [("S8 grid", (a, b), seed) for a in GRID_SPACING for b in GRID_RATIO for seed in SEEDS]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(_job, jobs)) + list(ex.map(_job7, SEEDS))
    json.dump(rows, open("results/stress.json", "w"), indent=1, default=float)
    plot([r for r in rows if r["x"] is not None and r["exp"] != "S8 grid"])
    plot_grid([r for r in rows if r["exp"] == "S8 grid"])
    # compact summary
    for name in list(SWEEPS) + ["S8 grid", "S7 difference data"]:
        print("==", name)
        sub = [r for r in rows if r["exp"] == name]
        for x in sorted({r["x"] for r in sub}, key=lambda v: (v is None, v)):
            rr = [r for r in sub if r["x"] == x]
            line = f"  x={x!s:6}"
            for m in rr[0]["res"]:
                cA = np.mean([r["res"][m]["cos_A"] for r in rr])
                rs = np.mean([r["res"][m]["resid"] for r in rr])
                re = [r["res"][m].get("rate_err") for r in rr]
                re = "" if re[0] is None else f" kerr {np.mean(re):.3f}"
                eA = np.mean([r["res"][m]["err_A"] for r in rr])
                line += f" | {m}: cosA {cA:.3f} errA {eA:.3f} resid {rs:.4f}{re}"
            ex_ = rr[0]["extra"]
            line += f" | rank GD/σ {[r['extra']['rank_gd'] for r in rr]}/{[r['extra']['rank_sigma'] for r in rr]} noise {ex_['noise_resid']:.4f}"
            if "ordering_cos" in ex_:
                line += f" | orderings cos {np.round(ex_['ordering_cos'], 3).tolist()} neg {ex_['neg_fraction_of_signal']:.2f}"
            print(line)
