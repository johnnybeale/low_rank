#!/usr/bin/env python3
"""Validate the donor error model (error_model.DonorErrors) for TtCarH at 1.0-3.0 A.

For each target resolution and each of its 3 donors: simulate the dark dataset of a
uniform Wilson crystal with donor errors and compare
  overall / outer-shell <I/sigma> and fraction of negative intensities
  with the donor's own deposited data and the PDB-median targets;
  <I/sigma> per shell (donor vs simulated);
  the detectability of the light-minus-dark change, total chi = sqrt(sum (dI/sigma(dI))^2),
  for 30 % I5.
Run:  python donor_errors_check.py   -> wilson_validation/donor_errors_check.{png,json}
"""
from __future__ import annotations

import json
import os
import sys
from typing import Final, TypeAlias, TypedDict

os.environ.setdefault("F_ACT", "0.3")
os.environ.setdefault("DARK_START", "1")
os.environ.setdefault("STATE_SET", "states_clean")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

import error_model as em  # noqa: E402
import sweep  # noqa: E402
from pdb_modelling.wilson.settings import BANDS, OUTER_QUANTILE, OUTPUT_DIR  # noqa: E402

RES: Final = list(BANDS)
Values: TypeAlias = NDArray[np.float64]


class _Comparison(TypedDict):
    targets: tuple[float, float]
    B: float
    n_refl: int
    donors: dict[str, dict[str, float | list[float]]]


def shell_isig(
    I: Values, sig: Values, s2: Values, *, n: int = em.DONOR_SHELLS
) -> tuple[Values, Values]:
    """Return mean I/σ and relative squared reciprocal spacing in each shell."""
    x = s2 / s2.max()
    e = np.quantile(x, np.linspace(0, 1, n + 1))
    k = np.clip(np.searchsorted(e, x, side="right") - 1, 0, n - 1)
    return np.array([np.mean(I[k == i] / sig[k == i]) for i in range(n)]), np.array([np.mean(x[k == i]) for i in range(n)])


def main() -> None:
    """Check the same precomputed factors used in the donor simulations."""
    out: dict[float, _Comparison] = {}
    for d in RES:
        (hkl, Fs, cell, _), metadata = sweep.diffraction_model(d, noise="donor")
        s2 = em.inv_d2(cell, hkl)
        top = s2 >= np.quantile(s2, OUTER_QUANTILE)
        Fd, F5 = Fs[0], 0.7 * Fs[0] + 0.3 * Fs[5]
        Id, I5 = np.abs(Fd) ** 2, np.abs(F5) ** 2
        t_all, t_hi = em.pdb_median_isigi(d)
        out[d] = dict(targets=(t_all, t_hi), B=metadata["B_mean"], n_refl=len(hkl), donors={})
        for pid in em.donors_for(d):
            dn = em.load_donor(pid)
            rng = np.random.default_rng(seed=0)
            errs = em.DonorErrors(Id, s2, dn, rng)
            sd, s5 = errs.sigma(Id), errs.sigma(I5)
            Iobs = Id + sd * rng.standard_normal(len(Id))
            sim_sh, xs = shell_isig(Id, sd, s2)
            don_sh = np.array([sh["i_over_sig"] for sh in dn["shells"]])
            snr = float(np.sqrt(np.sum((I5 - Id) ** 2 / (sd ** 2 + s5 ** 2))))
            r = dict(donor_d=dn["d"], donor_isig=dn["i_over_sig"], donor_isig_outer=dn["i_over_sig_outer"],
                     donor_neg=dn["frac_neg"], sim_isig=float(np.mean(Id / sd)),
                     sim_isig_outer=float(np.mean(Id[top] / sd[top])), sim_neg=float(np.mean(Iobs < 0)),
                     snr_dI=snr, shells_x=xs.tolist(), shells_sim=sim_sh.tolist(), shells_donor=don_sh.tolist())
            out[d]["donors"][pid] = r
            print(f"   {pid} ({dn['d']:.2f} A): <I/sig> donor {r['donor_isig']:.1f} sim {r['sim_isig']:.1f} | outer donor "
                  f"{r['donor_isig_outer']:.2f} sim {r['sim_isig_outer']:.2f} | neg donor {r['donor_neg']:.3f} sim {r['sim_neg']:.3f}"
                  f" | total chi {snr:.0f}", flush=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    with (OUTPUT_DIR / "donor_errors_check.json").open("w", encoding="utf-8") as stream:
        json.dump(out, stream, indent=1)
    figure(out)


def figure(out: dict[float, _Comparison]) -> None:
    """Plot donor comparisons and the detectability of a fixed I5 mixture."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figstyle as fs
    cols = {1.0: "#7b3fbf", 1.5: "#2a78d6", 2.0: "#222222", 2.5: "#eb6834", 3.0: "#1baf7a"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    for d, o in out.items():
        for i, (pid, r) in enumerate(o["donors"].items()):
            x = 1 / (np.array(r["shells_x"]) * (1 / d ** 2)) ** 0.5
            ax.plot(1 / x ** 2, r["shells_donor"], "-", color=cols[d], lw=1, alpha=0.5)
            ax.plot(1 / x ** 2, r["shells_sim"], "o", color=cols[d], ms=2.5, alpha=0.8,
                    label=f"{d:g} Å" if i == 0 else None)
    ax.set_yscale("log")
    ticks = [8, 4, 3, 2, 1.5, 1.2, 1.0]
    ax.set_xticks([1 / t ** 2 for t in ticks], [f"{t:g}" for t in ticks])
    ax.set_xlabel("resolution (Å)", fontsize=9, color=fs.INK2)
    ax.set_ylabel("⟨I/σ⟩ per shell", fontsize=9, color=fs.INK2)
    fs.title(ax, "(a) Simulated CarH vs donor, per shell", "lines: donor (deposited) · dots: simulated with donor errors")
    ax.legend(fontsize=7.5, frameon=False)
    ax = axes[1]
    for k, (lab, key_s, key_d, key_t) in enumerate((("overall", "sim_isig", "donor_isig", 0),
                                                     ("outer shell", "sim_isig_outer", "donor_isig_outer", 1))):
        for d, o in out.items():
            for pid, r in o["donors"].items():
                ax.plot(d + (k - 0.5) * 0.06, r[key_s], "o" if k == 0 else "s", color=cols[d], ms=5, mec="white")
            ax.plot([d - 0.1 + k * 0.1, d + k * 0.1], [o["targets"][key_t]] * 2, color="#9a9a95", lw=2)
    ax.set_yscale("log")
    ax.set_xlabel("target resolution (Å)", fontsize=9, color=fs.INK2)
    ax.set_ylabel("⟨I/σ⟩", fontsize=9, color=fs.INK2)
    fs.title(ax, "(b) Overall (circles) and outer-shell (squares) ⟨I/σ⟩", "grey bars: PDB median at d")
    ax = axes[2]
    ds = list(out)
    for d in ds:
        v = [r["snr_dI"] for r in out[d]["donors"].values()]
        ax.plot([d] * len(v), v, "o", color=cols[d], ms=6, mec="white")
    ax.plot(ds, [np.median([r["snr_dI"] for r in out[d]["donors"].values()]) for d in ds], "-", color="#2a78d6", lw=2,
            label="donor errors (median of 3)")
    ax.set_xlabel("target resolution (Å)", fontsize=9, color=fs.INK2)
    ax.set_yscale("log")
    ax.set_ylabel("total χ = √Σ (ΔI / σ(ΔI))²", fontsize=9, color=fs.INK2)
    fs.title(ax, "(c) Detectability of the light-minus-dark change", "30 % activation, I5, all reflections")
    ax.legend(fontsize=8, frameon=False)
    for a in axes:
        fs.clean(a)
    fig.suptitle("Donor error model: measured σ(I) of real PDB datasets, transferred in Wilson-normalised form",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUTPUT_DIR / "donor_errors_check.png", dpi=150)


if __name__ == "__main__":
    main()
