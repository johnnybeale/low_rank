"""Example outputs of resolve.py: point estimate, feasible band and truth.

Run:  .venv/bin/python resolve_examples.py -> figures/resolve_examples.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import datasets as ds
import lowrank as lr
import resolve as rs

HUES = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]

cases = []
X, tr = ds.d3_photocycle4(ground=(450, 35, 1.0))
g = lr.gaussian_spectra(tr["wl"], [450], 35, 1.0)[:, 0]
cases.append(("Difference data (S7, D3): ΔX = (A − αg)P", X, tr, dict(g=g)))
K = lr.K_from_edges(3, [(0, 1, 1.0), (1, 0, 1.0), (1, 2, 0.05)])
X, tr = ds.make(K, [1, 0, 0], [450, 530, 610])
cases.append(("True model 1⇄2→3 (S5, k₂₁ = 1)", X, tr, {}))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, (title, X, tr, kw) in zip(axes, cases):
    n = tr["K"].shape[0]
    r = rs.resolve(X, tr["t"], n=n, p0=tr["p0"], n_random=60, **kw)
    lo, hi = r["band_A"]
    A = r["A"] / np.abs(r["A"]).max(0)
    perm, _, _ = lr.match(r["A"].T, tr["A"].T)
    At = tr["A"][:, perm]
    At = At / np.abs(At).max(0)
    off = 0
    for i in range(n):
        c = HUES[i]
        ax.fill_between(tr["wl"], lo[:, i] + off, hi[:, i] + off, color=c, alpha=0.18, lw=0)
        ax.plot(tr["wl"], A[:, i] + off, color=c, lw=1.8, label="point estimate" if i == 0 else None)
        ax.plot(tr["wl"], At[:, i] + off, color="black", lw=0.9, ls="--", label="truth" if i == 0 else None)
        ax.text(702, off, f"state {i + 1}", fontsize=8, va="center", color=c)
        ax.axhline(off, color="0.85", lw=0.6)
        off -= 2.3 if "Difference" in title else 1.3
    s = lr.score(tr, r["A"], r["P"])
    rates = rs.rate_constant_ranges(r)
    note = (f"error {100 * s['err_A']:.1f}% · feasible spread {100 * r['spread']:.0f}% · "
            f"LOF {r['lof']:.3f}" + (f" · α = {r['alpha']:.2f}" if "g" in kw else ""))
    ax.set_title(title, fontsize=10, loc="left")
    ax.text(0, -0.22, note, transform=ax.transAxes, fontsize=8.5, color="0.3")
    if "S5" in title:
        k21 = rates.get((1, 0), (0, 0))
        k12 = rates.get((0, 1), (0, 0))
        ax.text(0, -0.29, f"feasible k₁₂ {k12[0]:.2f}–{k12[1]:.2f}, k₂₁ {k21[0]:.2f}–{k21[1]:.2f} /ps (true 1.0, 1.0)",
                transform=ax.transAxes, fontsize=8.5, color="0.3")
    ax.set_yticks([])
    ax.set_xlabel("wavelength (nm)", fontsize=9)
    ax.set_xlim(400, 730)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
fig.suptitle("Constrained kinetic resolution: point estimate (colour), feasible band (shaded), truth (dashed)",
             fontsize=10)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig("figures/resolve_examples.png", dpi=130)
