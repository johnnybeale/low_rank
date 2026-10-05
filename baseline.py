"""All methods on the three baseline datasets (1% noise).

Run:  .venv/bin/python baseline.py  -> results/baseline.json, figures/baseline_spectra.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import datasets as ds
import lowrank as lr


def run_all(X, tr, name):
    n = tr["K"].shape[0]
    parallel = "parallel" in name
    out = {}
    r = lr.paper_svd_recipe(X, tr["t"], n, "parallel" if parallel else "linear")
    out["Draft SVD recipe"] = r
    if parallel:
        r = lr.target_fit(X, tr["t"], lr.parallel_K, n - 1, tr["p0"])
    else:
        r = lr.chain_fit_nonneg(X, tr["t"], tr["p0"])
    out["Global + target fit"] = r
    out["NMF"] = lr.nmf(X, n)
    return out


def scaled_to_truth(A_true, A_est):
    """Pair components to the truth and rescale each by least squares, for plotting."""
    perm, _, _ = lr.match(A_true.T, A_est.T)
    A = A_est[:, perm]
    c = np.sum(A * A_true, 0) / np.sum(A * A, 0)
    return A * c


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    table = []
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True)
    for row, (name, f) in enumerate(ds.BASELINE.items()):
        X, tr = f(noise=0.01)
        res = run_all(X, tr, name)
        for col, (meth, r) in enumerate(res.items()):
            s = lr.score(tr, r["A"], r["P"])
            rates = r.get("rates")
            table.append(dict(dataset=name, method=meth, **s,
                              resid=lr.rel_resid(X, r["A"] @ r["P"]),
                              rates=None if rates is None else np.round(rates, 4).tolist()))
            ax = axes[row, col]
            A = scaled_to_truth(tr["A"], r["A"])
            for k in range(A.shape[1]):
                ax.plot(tr["wl"], tr["A"][:, k], color=f"C{k}", lw=1, ls="--")
                ax.plot(tr["wl"], A[:, k], color=f"C{k}", lw=1.6)
            ax.axhline(0, color="0.6", lw=0.5)
            ax.set_title(f"{name.split()[0]} · {meth}\nspectral cos {s['cos_A']:.3f}", fontsize=9)
            if col == 0:
                ax.set_ylabel("signal (a.u.)")
            if row == 2:
                ax.set_xlabel("wavelength (nm)")
    fig.suptitle("Recovered state spectra (solid) vs truth (dashed), 1% noise", fontsize=11)
    fig.tight_layout()
    fig.savefig("figures/baseline_spectra.png", dpi=130)
    json.dump(table, open("results/baseline.json", "w"), indent=1)
    for t in table:
        print(f"{t['dataset']:24s} {t['method']:22s} cosA {t['cos_A']:.3f} cosP {t['cos_P']:.3f} "
              f"resid {t['resid']:.4f} rates {t['rates']}")
