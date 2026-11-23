#!/usr/bin/env python3
"""Validate the donor error model (error_model.DonorErrors) for TtCarH at 1.0-3.0 A.

For each target resolution and each of its 3 donors: simulate the dark dataset of a
PDB-median crystal (mean B = PDB median at d) with donor errors and compare
  overall / outer-shell <I/sigma> and fraction of negative intensities
  with the donor's own deposited data and the PDB-median targets;
  <I/sigma> per shell (donor vs simulated);
  the detectability of the light-minus-dark change, total chi = sqrt(sum (dI/sigma(dI))^2),
  for 30 % I5, against the
  old parametric model (setup_resolution).
Run:  python donor_errors_check.py   -> donor_errors_check.png, donor_errors_check.json
"""
import json
import os
import sys

os.environ.setdefault("F_ACT", "0.3")
os.environ.setdefault("DARK_START", "1")
os.environ.setdefault("STATE_SET", "states_clean")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import error_model as em  # noqa: E402
import sweep  # noqa: E402

RES = [1.0, 1.5, 2.0, 2.5, 3.0]


def shell_isig(I, sig, s2, n=20):
    x = s2 / s2.max()
    e = np.quantile(x, np.linspace(0, 1, n + 1))
    k = np.clip(np.searchsorted(e, x, side="right") - 1, 0, n - 1)
    return np.array([np.mean(I[k == i] / sig[k == i]) for i in range(n)]), np.array([np.mean(x[k == i]) for i in range(n)])


def main():
    cal = em.load_cal()
    out = {}
    for d in RES:
        hkl, Fs, cell, sg = sweep.state_sf(d)
        s2 = em.inv_d2(cell, hkl)
        centric = em.centric_flags(hkl, sg)
        top = s2 >= np.quantile(s2, 0.95)
        dB = em.pdb_median_B(d) - em.model_mean_B()
        scale = em.donor_scale(hkl, cell, dB)
        Fd, F5 = Fs[0] * scale, (0.7 * Fs[0] + 0.3 * Fs[5]) * scale
        Id, I5 = np.abs(Fd) ** 2, np.abs(F5) ** 2
        t_all, t_hi = em.pdb_median_isigi(d)
        # old parametric model
        su = em.setup_resolution(Fs[0], hkl, cell, d, cal)
        sp_d = em.sigma_I(np.abs(Fs[0] * su["scale"]) ** 2, s2, cal, su["sig_scale"])
        sp_5 = em.sigma_I(np.abs(F5 / scale * su["scale"]) ** 2, s2, cal, su["sig_scale"])
        dI_p = np.abs(F5 / scale * su["scale"]) ** 2 - np.abs(Fs[0] * su["scale"]) ** 2
        snr_param = float(np.sqrt(np.sum(dI_p ** 2 / (sp_d ** 2 + sp_5 ** 2))))
        out[d] = dict(targets=(t_all, t_hi), B=em.pdb_median_B(d), n_refl=int(len(hkl)), snr_param=snr_param, donors={})
        print(f"{d} A: {len(hkl)} reflections, mean B {em.pdb_median_B(d):.1f}; PDB-median <I/sig> {t_all:.1f} / outer {t_hi:.2f}; "
              f"old parametric model total chi {snr_param:.2f}")
        for pid in em.donors_for(d):
            dn = em.load_donor(pid)
            rng = np.random.default_rng(0)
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
    json.dump({str(k): v for k, v in out.items()}, open(os.path.join(HERE, "donor_errors_check.json"), "w"), indent=1)
    figure(out)


def figure(out):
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
    ax.plot(ds, [out[d]["snr_param"] for d in ds], "s--", color="#9a9a95", lw=1.5, label="old parametric model")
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
    fig.savefig(os.path.join(HERE, "donor_errors_check.png"), dpi=150)


if __name__ == "__main__":
    main()
