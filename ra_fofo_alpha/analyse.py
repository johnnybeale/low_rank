#!/usr/bin/env python3
"""Step 3: constrained kinetic resolution on Xtrapol8 FoFo maps, with alpha from
Xtrapol8's occupancy estimate (difference-map maximisation).

Inputs (from steps 1-2):
  ../pdb_modelling/f0.30_clean_darkstart/sf.npz      truth (complex F of the six states, delays)
  x8/<delay>/x8out/<delay>_mFoFo.mtz                 Xtrapol8 FoFo (FOFOWT, PHIFOFOWT)
  x8/<delay>/x8out/fromscaleit.mtz                   Xtrapol8-scaled F_obs_ref (dark)
  x8/<delay>/run.log                                 "Difference map maximization: Best alpha ... occupancy of X"

Maps: FoFo from Xtrapol8's coefficients; dark map from the exact dark-model
structure factors put on Xtrapol8's scale (median F_obs_ref / |F_dark|), so
FoFo and dark share a scale and extrapolated maps are dark + FoFo / occupancy.
Same 0.5 A grid and 6 A cofactor mask as the other TtCarH analyses.

Xtrapol8 rejects FoFo outliers separately at each delay (FOFOWT = 0). The analysis runs
on the FoFo as written ("as_is") and on one common reflection set that drops every
reflection rejected at any delay ("common_set", the main result).

The method is run with
  xtrapol8   alpha = median Xtrapol8 occupancy over delays >= 10 ns (after I1 formation)
  minimal    alpha = smallest value giving non-negative absolute maps (the earlier default)
  true       alpha = 0.3 (the true activation fraction), for reference
and scored against the truth (lifetimes, populations, difference- and extrapolated-map CC).

Run:  python analyse.py   (X8_DIR / OUT_DIR override the input and output folders)
        -> results/occupancy_per_delay.csv, results/summary.json, results/fofo_alpha.png
"""
import csv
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

import analyse as an  # noqa: E402
import lowrank as lr  # noqa: E402
import populations as pop  # noqa: E402
import resolve as rs  # noqa: E402

F_TRUE = 0.3
X8 = os.environ.get("X8_DIR", os.path.join(HERE, "x8"))
OUT = os.environ.get("OUT_DIR", os.path.join(HERE, "results"))
STEPS = ["dark→I1", "I1→I2", "I2→I3", "I3→I4", "I4→I5"]


def parse_log(path):
    txt = open(path, errors="replace").read()
    out = {}
    for key, lab in (("maximization", "max"), ("PearsonCC", "pcc")):
        m = re.search(rf"Difference map {key}: Best alpha value is ([\d.]+), meaning an occupancy of ([\d.]+)", txt)
        if m:
            out[f"alpha_{lab}"], out[f"occ_{lab}"] = float(m.group(1)), float(m.group(2))
    return out


def amp_table(mtz, lab, sg):
    hkl = np.array(mtz.make_miller_array(), dtype=int)
    v = np.array(mtz.column_with_label(lab).array)
    asu, ops = gemmi.ReciprocalAsu(sg), sg.operations()
    return {tuple(asu.to_asu(list(map(int, h)), ops)[0]): x for h, x in zip(hkl, v)}


def main():
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(pop.OUT, "sf.npz"))
    hkl, Fs, t = z["hkl"], z["F_state"], z["delays"]
    cell = gemmi.UnitCell(*z["cell"])
    sg = gemmi.find_spacegroup_by_name(str(z["sg"]))
    names = [f"t{j:02d}_{tt:.2e}s" for j, tt in enumerate(t)]
    size = [int(np.ceil(p / an.SPACING / 2) * 2) for p in (cell.a, cell.b, cell.c)]
    m = an.make_masks(size, cell)["cofactor"]

    # --- Xtrapol8 outputs per delay
    # Xtrapol8 rejects FoFo outliers separately for each delay (correction factor c = 0,
    # so FOFOWT = 0 with an undefined phase). A reflection that is present at some delays
    # and zero at others is not linear in the populations and biases the lifetimes
    # (I3->I4 +12 % here). Fix: one common reflection set, dropping every reflection
    # rejected at any delay. Both versions are analysed.
    rows, coefs = [], []
    Pkin = pop.activated(t)
    for j, nm in enumerate(names):
        run = os.path.join(X8, nm)
        info = dict(name=nm, delay_s=float(t[j]),
                    true_changed_fraction=float(F_TRUE * (1 - Pkin[0, j])),  # activated and no longer dark-like
                    **parse_log(os.path.join(run, "run.log")))
        fofo = [p for p in glob.glob(os.path.join(run, "x8out", "*FoFo*.mtz")) if "occupancy" not in p]
        mtz = gemmi.read_mtz_file(fofo[0])
        h = np.array(mtz.make_miller_array(), dtype=int)
        amp = np.array(mtz.column_with_label("FOFOWT").array, float)
        phi = np.radians(np.array(mtz.column_with_label("PHIFOFOWT").array, float))
        coefs.append({tuple(k): a * np.exp(1j * p) for k, a, p in zip(h, amp, phi)})
        info["n_rejected"] = int(np.sum(amp == 0))
        rows.append(info)
    common = sorted(set.intersection(*[set(c) for c in coefs]))
    rejected_any = np.array([any(c[k] == 0 for c in coefs) for k in common])
    h_common = np.array(common, dtype=int)
    sets = {}
    for label, keep in (("as_is", np.ones(len(common), bool)), ("common_set", ~rejected_any)):
        sets[label] = np.array([an.to_map(h_common[keep], np.array([c[k] for k in common])[keep],
                                          cell, sg, size)[m] for c in coefs]).T   # (voxels, delays)
    n_drop = int(rejected_any.sum())

    # --- dark map on Xtrapol8's scale
    sc = gemmi.read_mtz_file(os.path.join(X8, names[-1], "x8out", "fromscaleit.mtz"))
    ref = amp_table(sc, "F_obs_ref", sg)
    asu, ops = gemmi.ReciprocalAsu(sg), sg.operations()
    keys = [tuple(asu.to_asu(list(map(int, h)), ops)[0]) for h in hkl]
    ratio = np.array([ref[k] / abs(F) for k, F in zip(keys, Fs[0]) if k in ref and abs(F) > 0])
    k_x8 = float(np.median(ratio))
    rho = np.array([an.to_map(hkl, F, cell, sg, size)[m] for F in Fs])   # truth, model scale
    g_dark = k_x8 * rho[0]                                                # dark map on Xtrapol8 scale

    # --- truth
    inter = list(range(1, 6))
    A_true = (rho[1:] - rho[0]).T                                         # difference maps (scale-free scoring)
    tau_true = np.array(sorted([pop.TAU_FORM] + list(pop.LIFETIMES)))
    cc = lambda a, b: float(np.corrcoef(a, b)[0, 1])

    occ = np.array([r.get("occ_max", np.nan) for r in rows])
    late = t >= 1e-8
    alpha_x8 = float(np.nanmedian(occ[late]))

    results = dict(k_xtrapol8_scale=k_x8, alpha_xtrapol8=alpha_x8, f_true=F_TRUE,
                   occ_max_late_range=[float(np.nanmin(occ[late])), float(np.nanmax(occ[late]))])
    results["n_reflections_common"] = len(common)
    results["n_dropped_rejected_any_delay"] = n_drop
    print(f"{len(common)} reflections in every delay; {n_drop} rejected by Xtrapol8 at some delay "
          f"({100 * n_drop / len(common):.1f} %), dropped from all delays in the common set", flush=True)
    for set_label, X in (("as_is", sets["as_is"]), ("common_set", sets["common_set"])):
        tgt = results if set_label == "common_set" else results.setdefault("as_is", {})
        print(f"-- FoFo {set_label}", flush=True)
        A_or = X @ np.linalg.pinv(Pkin)
        tgt["oracle_dmap_cc"] = [cc(A_or[:, i], A_true[:, i - 1]) for i in inter]
        for label, alpha in (("xtrapol8", alpha_x8), ("minimal", None), ("true", F_TRUE)):
            r = rs.resolve(X, t, n=6, p0=np.eye(6)[0], g=g_dark, g_floor=1.2 * g_dark.min(),
                           n_random=12, max_rows=8000, alpha_fixed=alpha)
            perm, _, _ = lr.match(A_true.T, r["A"].T)
            rest = [jj for jj in range(6) if jj not in list(perm)]
            P_found = np.vstack([r["P"][rest], r["P"][perm]])
            tau = np.array(sorted(1 / r["rates"]))
            a_used = max(r["alpha"], 1e-9)
            ext = [cc(g_dark + r["A"][:, perm[i]] / a_used, rho[i + 1]) for i in range(5)]
            tgt[label] = dict(
                alpha=float(r["alpha"]), lifetimes=tau.tolist(),
                lifetime_err_pct=(100 * (tau - tau_true) / tau_true).tolist(),
                worst_lifetime_err_pct=float(100 * (10 ** np.max(np.abs(np.log10(tau / tau_true))) - 1)),
                pop_err=float(np.abs(P_found - Pkin).max()),
                dmap_cc=[cc(r["A"][:, perm[i]], A_true[:, i]) for i in range(5)],
                ext_cc=ext, spread=float(r["spread"]), lof=float(r["lof"]),
                P_found=P_found.tolist())
            print(f"{label:9s} alpha {r['alpha']:.3f} | lifetimes "
                  + ", ".join(f"{s} {e:+.1f}%" for s, e in zip(STEPS, tgt[label]['lifetime_err_pct']))
                  + f" | pop err {tgt[label]['pop_err']:.3f} | dmap CC {min(tgt[label]['dmap_cc']):.3f}"
                  f" | ext CC {min(ext):.3f}", flush=True)
    results["dark_cc"] = [cc(rho[0], rho[i]) for i in inter]
    results["tau_true"] = tau_true.tolist()

    with open(os.path.join(OUT, "occupancy_per_delay.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: (k != "name", k)))
        w.writeheader()
        w.writerows(rows)
    json.dump(results, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    print(f"Xtrapol8 scale vs model: {k_x8:.3f}; alpha from Xtrapol8 (median occupancy, >= 10 ns): {alpha_x8:.3f} "
          f"(range {results['occ_max_late_range'][0]:.2f}-{results['occ_max_late_range'][1]:.2f}); true f = {F_TRUE}")
    figure(rows, results, t, Pkin)


def figure(rows, res, t, Pkin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figstyle as fs
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    ax.plot(t, [r.get("occ_max", np.nan) for r in rows], "o-", color="#2a78d6", lw=2, ms=5,
            label="Xtrapol8 occupancy (maximisation)")
    ax.plot(t, [r.get("occ_pcc", np.nan) for r in rows], "s--", color="#9ec5f4", lw=1.2, ms=4,
            label="Xtrapol8 occupancy (Pearson CC)")
    ax.plot(t, [r["true_changed_fraction"] for r in rows], color="#222222", lw=1.2, ls=":",
            label="true fraction no longer dark-like")
    ax.axhline(F_TRUE, color="#8a8a85", lw=0.8)
    ax.set_xscale("log"); fs.time_axis(ax)
    ax.set_ylabel("occupancy", fontsize=9, color=fs.INK2); ax.set_xlabel("delay", fontsize=9, color=fs.INK2)
    fs.title(ax, "(a) Occupancy estimated per delay", f"used: median from 10 ns = {res['alpha_xtrapol8']:.2f}; true f = {F_TRUE}")
    ax.legend(fontsize=7.5, frameon=False)
    ax = axes[1]
    Pf = np.array(res["xtrapol8"]["P_found"])
    names = ["dark*", "I1", "I2", "I3", "I4", "I5"]
    tf = np.logspace(np.log10(t[0]) - 0.3, np.log10(t[-1]) + 0.3, 400)
    Pt = pop.activated(tf)
    for i, n in enumerate(names):
        ax.plot(tf, Pt[i], color=fs.COLOR[n], lw=1.5, alpha=0.55)
        ax.plot(t, Pf[i], "o", color=fs.COLOR[n], ms=4.5, mec="white", mew=0.5)
    ax.set_xscale("log"); fs.time_axis(ax)
    ax.set_xlabel("delay", fontsize=9, color=fs.INK2); ax.set_ylabel("fraction of activated molecules", fontsize=9, color=fs.INK2)
    fs.title(ax, "(b) Populations, α from Xtrapol8", "lines: truth · dots: recovered")
    ax = axes[2]
    x = np.arange(5)
    ax.bar(x - 0.3, res["as_is"]["xtrapol8"]["lifetime_err_pct"], width=0.19, color="#d8d8d4",
           label="FoFo as Xtrapol8 writes it (per-delay outlier rejection)")
    for k, (lab, col) in enumerate((("xtrapol8", "#2a78d6"), ("minimal", "#eb6834"), ("true", "#8a8a85"))):
        ax.bar(x - 0.1 + k * 0.2, res[lab]["lifetime_err_pct"], width=0.19, color=col,
               label=f"common reflection set, α {lab} ({res[lab]['alpha']:.2f})")
    ax.axhline(0, color="#9a9a95", lw=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.7 * (hi - lo))       # room for the legend above the bars
    ax.set_xticks(x, STEPS, fontsize=8)
    ax.set_ylabel("lifetime error (%)", fontsize=9, color=fs.INK2)
    fs.title(ax, "(c) Lifetimes by choice of α", "error-free data; Xtrapol8 FoFo input; "
             f"{res['n_dropped_rejected_any_delay']} reflections rejected at some delay dropped")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    for a in axes:
        fs.clean(a)
    fig.suptitle("TtCarH, error-free, 30 % activation, 28 delays, 1.5 Å: method on Xtrapol8 FoFo with Xtrapol8 occupancy",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT, "fofo_alpha.png"), dpi=150)


if __name__ == "__main__":
    main()
