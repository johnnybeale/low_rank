#!/usr/bin/env python3
"""Step 4: constrained kinetic resolution on Xtrapol8 extrapolated structure factors.

Inputs (from steps 1-2; no new Xtrapol8 runs):
  ../pdb_modelling/f0.30_clean_darkstart/sf.npz        truth
  x8/<delay>/x8out/occupancy_<q>/<delay>_occ<q>_Fextr.mtz   FEXTR = F_ref + (F_light - F_ref)/q,
                                                       negatives truncated (truncate_and_fill)
  x8/<delay>/x8out/fromscaleit.mtz                     F_obs_ref (dark on Xtrapol8's scale)
  x8/<delay>/x8out/<delay>_mFoFo.mtz                   to find reflections rejected as FoFo outliers
  x8/<delay>/run.log                                   Xtrapol8's best occupancy per delay

Data for the method, per delay: map of (FEXTR - F_obs_ref) with dark phases in the 6 A
cofactor mask, i.e. the extrapolated map minus the dark map (= delta rho / q, plus
whatever truncation of negative FEXTR adds). FEXTR comes out of truncate on its own scale,
so each delay's FEXTR is first rescaled (k, B) to F_obs_ref. Variants:
  common q = Xtrapol8 median (from 10 ns)  one occupancy for every delay
  common q = 0.30 (true f)                 for reference
  per-delay q                              each delay at its own Xtrapol8 best occupancy
each on the reflections as written ("as_is"; a reflection missing at a delay contributes 0)
and on one common reflection set ("common_set": drop every reflection missing from any
Fextr file or rejected as a FoFo outlier at any delay).

alpha: with a correct extrapolation the absolute states are dark + A, i.e. alpha = 1
("face value"); the minimal-alpha rule is also run.

Run:  python analyse_fextr.py   (X8_DIR / OUT_DIR override the input and output folders)
      -> results/fextr_summary.json, results/fextr.png
"""
import glob
import json
import os
import re
import sys

os.environ.update(F_ACT="0.3", DARK_START="1", STATE_SET="states_clean")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pdb_modelling"))
sys.path.insert(0, os.path.join(HERE, ".."))

import gemmi  # noqa: E402
import numpy as np  # noqa: E402

import analyse as an  # noqa: E402  (pdb_modelling/analyse.py)
import lowrank as lr  # noqa: E402
import populations as pop  # noqa: E402
import resolve as rs  # noqa: E402

F_TRUE = 0.3
X8 = os.environ.get("X8_DIR", os.path.join(HERE, "x8"))
OUT = os.environ.get("OUT_DIR", os.path.join(HERE, "results"))
STEPS = ["dark→I1", "I1→I2", "I2→I3", "I3→I4", "I4→I5"]


def best_occ(path):
    m = re.search(r"Difference map maximization: Best alpha value is ([\d.]+), meaning an occupancy of ([\d.]+)",
                  open(path, errors="replace").read())
    return float(m.group(2))


def table(path, lab):
    mtz = gemmi.read_mtz_file(path)
    h = np.array(mtz.make_miller_array(), dtype=int)
    v = np.array(mtz.column_with_label(lab).array, float)
    return {tuple(k): x for k, x in zip(h, v)}


def main():
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(pop.OUT, "sf.npz"))
    hkl, Fs, t = z["hkl"], z["F_state"], z["delays"]
    cell = gemmi.UnitCell(*z["cell"])
    sg = gemmi.find_spacegroup_by_name(str(z["sg"]))
    names = [f"t{j:02d}_{tt:.2e}s" for j, tt in enumerate(t)]
    size = [int(np.ceil(p / an.SPACING / 2) * 2) for p in (cell.a, cell.b, cell.c)]
    m = an.make_masks(size, cell)["cofactor"]
    T = len(t)

    # --- truth and dark phases, indexed by hkl as stored in sf.npz
    idx = {tuple(k): i for i, k in enumerate(hkl)}
    phd = np.exp(1j * np.angle(Fs[0]))
    rho = np.array([an.to_map(hkl, F, cell, sg, size)[m] for F in Fs])
    A_true = (rho[1:] - rho[0]).T
    tau_true = np.array(sorted([pop.TAU_FORM] + list(pop.LIFETIMES)))
    Pkin = pop.activated(t)
    cc = lambda a, b: float(np.corrcoef(a, b)[0, 1])

    # --- Xtrapol8 inputs
    ref = table(os.path.join(X8, names[-1], "x8out", "fromscaleit.mtz"), "F_obs_ref")
    keys = [k for k in ref if k in idx]
    Fd_abs = np.abs(Fs[0][[idx[k] for k in keys]])
    k_x8 = float(np.median(np.array([ref[k] for k in keys]) / Fd_abs))
    g_dark = k_x8 * rho[0]
    occ_best = np.array([best_occ(os.path.join(X8, nm, "run.log")) for nm in names])
    q_x8 = float(np.median(occ_best[t >= 1e-8]))
    rejected = set()
    for nm in names:
        fofo = table(glob.glob(os.path.join(X8, nm, "x8out", "*_mFoFo.mtz"))[0], "FOFOWT")
        rejected |= {k for k, v in fofo.items() if v == 0}

    s2 = {k: 1 / cell.calculate_d(list(k)) ** 2 for k in keys}

    def fextr(nm, q):
        """FEXTR rescaled to Xtrapol8's reference scale. Xtrapol8 runs FEXTR through truncate,
        which puts it on its own (Wilson) scale, ~0.66x F_obs_ref with B ~ +2.3 A^2, slightly
        different at every delay. Fit log(FEXTR / F_obs_ref) = log k - B s^2/4 (unweighted,
        reflections with F_obs_ref above 0.2x its median) and divide it out."""
        tb = table(os.path.join(X8, nm, "x8out", f"occupancy_{q:.3f}", f"{nm}_occ{q:.3f}_Fextr.mtz"), "FEXTR")
        ks = [k for k in tb if k in ref and tb[k] > 0]
        fr = np.array([ref[k] for k in ks]); fe = np.array([tb[k] for k in ks]); ss = np.array([s2[k] for k in ks])
        use = fr > 0.2 * np.median(fr)
        c = np.linalg.lstsq(np.c_[np.ones(use.sum()), -ss[use] / 4], np.log(fe[use] / fr[use]), rcond=None)[0]
        scale_fit.setdefault(q if len(set(qs)) == 1 else "per-delay", []).append((float(np.exp(c[0])), float(c[1])))
        return {k: v / (np.exp(c[0] - c[1] * s2[k] / 4)) for k, v in tb.items() if k in s2}

    schemes = {"common q = %.2f (Xtrapol8 median)" % q_x8: [q_x8] * T,
               "common q = %.2f (true f)" % F_TRUE: [F_TRUE] * T,
               "per-delay q (Xtrapol8 best per delay)": list(occ_best)}
    results = dict(k_xtrapol8_scale=k_x8, q_xtrapol8=q_x8, occ_best_per_delay=occ_best.tolist(),
                   f_true=F_TRUE, tau_true=tau_true.tolist(), runs={})
    scale_fit = {}
    for sname, qs in schemes.items():
        tabs = [fextr(nm, q) for nm, q in zip(names, qs)]
        present_all = set(keys).intersection(*[set(tb) for tb in tabs])
        missing_any = set(keys) - present_all
        for set_label in ("as_is", "common_set"):
            drop = (missing_any | rejected) if set_label == "common_set" else set()
            use = [k for k in keys if k not in drop]
            h_use = np.array(use, dtype=int)
            ph = phd[[idx[k] for k in use]]
            X = np.array([an.to_map(h_use, np.array([(tb[k] - ref[k]) if k in tb else 0.0 for k in use]) * ph,
                                    cell, sg, size)[m] for tb in tabs]).T
            for alabel, afix in (("face value (alpha = 1)", 1.0), ("minimal alpha", None)):
                r = rs.resolve(X, t, n=6, p0=np.eye(6)[0], g=g_dark, g_floor=1.2 * g_dark.min(),
                               n_random=12, max_rows=8000, alpha_fixed=afix)
                perm, _, _ = lr.match(A_true.T, r["A"].T)
                rest = [jj for jj in range(6) if jj not in list(perm)]
                P_found = np.vstack([r["P"][rest], r["P"][perm]])
                tau = np.array(sorted(1 / r["rates"]))
                err = 100 * (tau - tau_true) / tau_true
                a_used = max(r["alpha"], 1e-9)
                ext = [cc(g_dark + r["A"][:, perm[i]] / a_used, rho[i + 1]) for i in range(5)]
                key = f"{sname} | {set_label} | {alabel}"
                results["runs"][key] = dict(
                    q=list(map(float, qs)), set=set_label, n_reflections=len(use), alpha=float(r["alpha"]),
                    lifetime_err_pct=err.tolist(), pop_err=float(np.abs(P_found - Pkin).max()),
                    dmap_cc=[cc(r["A"][:, perm[i]], A_true[:, i]) for i in range(5)], ext_cc=ext,
                    lof=float(r["lof"]), P_found=P_found.tolist())
                print(f"{key:78s} | " + ", ".join(f"{s} {e:+.1f}%" for s, e in zip(STEPS, err))
                      + f" | pop err {results['runs'][key]['pop_err']:.3f} | alpha {r['alpha']:.2f}"
                      f" | dmap CC {min(results['runs'][key]['dmap_cc']):.3f} | ext CC {min(ext):.3f}", flush=True)
    results["fextr_scale_k_B"] = {str(k): v for k, v in scale_fit.items()}
    json.dump(results, open(os.path.join(OUT, "fextr_summary.json"), "w"), indent=1, default=float)
    figure(results, t, Pkin)


def figure(res, t, Pkin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figstyle as fs
    runs = res["runs"]
    keys = [k for k in runs if "face value" in k]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    ax = axes[0]
    x = np.arange(5)
    cols = ["#9ec5f4", "#2a78d6", "#d8d8d4", "#8a8a85", "#f5b48f", "#eb6834"]
    w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        ax.bar(x - 0.4 + (i + 0.5) * w, np.clip(runs[k]["lifetime_err_pct"], -60, 60), width=w * 0.95,
               color=cols[i % len(cols)], label=k.replace(" | face value (alpha = 1)", ""))
    ax.axhline(0, color="#9a9a95", lw=0.8)
    ax.set_xticks(x, STEPS, fontsize=8)
    ax.set_ylabel("lifetime error (%), clipped at ±60", fontsize=9, color=fs.INK2)
    fs.title(ax, "(a) Lifetimes from extrapolated maps", "error-free; Xtrapol8 Fextr minus dark, dark phases")
    ax.legend(fontsize=7, frameon=False)
    for ax, (k, title) in zip(axes[1:], ((keys[1], "(b) Populations, common q, common set"),
                                         (keys[-1], "(c) Populations, per-delay q, common set"))):
        Pf = np.array(runs[k]["P_found"])
        tf = np.logspace(np.log10(t[0]) - 0.3, np.log10(t[-1]) + 0.3, 400)
        Pt = pop.activated(tf)
        for i, n in enumerate(["dark*", "I1", "I2", "I3", "I4", "I5"]):
            ax.plot(tf, Pt[i], color=fs.COLOR[n], lw=1.5, alpha=0.55)
            ax.plot(t, Pf[i], "o", color=fs.COLOR[n], ms=4, mec="white", mew=0.5)
        ax.set_xscale("log"); fs.time_axis(ax)
        ax.set_xlabel("delay", fontsize=9, color=fs.INK2)
        fs.title(ax, title, f"pop err {runs[k]['pop_err']:.3f}; lines truth, dots recovered")
    for a in axes:
        fs.clean(a)
    fig.suptitle("TtCarH, error-free, 30 % activation, 28 delays, 1.5 Å: method on Xtrapol8 extrapolated structure factors",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT, "fextr.png"), dpi=150)


if __name__ == "__main__":
    main()
