#!/usr/bin/env python3
"""Collect ra_quality_grid results: one row per grid cell and input -> summary/cells.csv,
and the overview figure summary/quality_grid.png:
  (a) occupancy x noise level at 2.0 A, median worst lifetime error (q-weighted maps)
  (b) every grid cell: median worst lifetime error vs total chi (signal-to-noise of the series)
  (c) the same vs Riso(signal) / Riso(noise)
Occupancy is limited to <= 50 % (paper scope); 6 delays (= number of states) are left out.
Run:  python aggregate.py [--input "FoFo maps, q-weighted"]
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pdb_modelling"))
INPUTS = ["FoFo maps, q-weighted", "dF / sigma"]
RES_COL = {1.0: "#104281", 1.5: "#1c5cab", 2.0: "#2a78d6", 2.5: "#5598e7", 3.0: "#86b6ef"}  # ordinal blue
GRID_MK = {"occupancy": "o", "delays": "s", "noise": "^", "occ_noise": "D"}


def load():
    rows = [json.load(open(p)) for p in glob.glob(os.path.join(HERE, "results", "*", "*.json"))]
    return [r for r in rows if r["seed"] >= 0 and r["f"] <= 0.5 + 1e-9 and r["n_delays"] > 6]


def cells(R):
    import grid_check as gc
    grids = {gc.key(p): p["grids"] for p in gc.design()}
    by = {}
    for r in R:
        by.setdefault(r["point"], []).append(r)
    out = []
    for pt, rs in sorted(by.items()):
        q = lambda k: float(np.median([r["quality"][k] for r in rs]))
        for inp in INPUTS:
            w = np.array([r["inputs"][inp]["worst"] if r["inputs"][inp]["status"] == "ok" else np.inf for r in rs])
            e34 = [abs(r["inputs"][inp]["lifetime_err_pct"][3]) for r in rs if r["inputs"][inp]["status"] == "ok"]
            out.append(dict(point=pt, grids="+".join(grids[pt]), d=rs[0]["d"], f=rs[0]["f"], n_delays=rs[0]["n_delays"],
                            noise_scale=rs[0]["noise_scale"], input=inp, n_rep=len(rs),
                            median_worst_pct=float(np.median(w)), frac_within_10pct=float(np.mean(w < 10)),
                            frac_within_5pct=float(np.mean(w < 5)), median_I3I4_pct=float(np.median(e34)),
                            riso_signal=q("riso_signal"), riso_noise=q("riso_noise"),
                            riso_ratio=float(np.median([r["quality"]["riso_signal"] / r["quality"]["riso_noise"] for r in rs])),
                            chi_total=q("chi_total")))
    return out


def figure(C, inp, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figstyle as fs
    C = [c for c in C if c["input"] == inp]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15]))
    # (a) occupancy x noise
    ax = axes[0]
    F = sorted({c["f"] for c in C if "occ_noise" in c["grids"]})
    K = sorted({c["noise_scale"] for c in C if "occ_noise" in c["grids"]})
    M = np.full((len(F), len(K)), np.nan)
    for c in C:
        if "occ_noise" in c["grids"]:
            M[F.index(c["f"]), K.index(c["noise_scale"])] = c["median_worst_pct"]
    im = ax.imshow(np.log10(np.clip(M, 1, 1000)), cmap="Blues", vmin=0, vmax=3, origin="lower", aspect="auto")
    for i in range(len(F)):
        for j in range(len(K)):
            v = M[i, j]
            ax.text(j, i, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 30 else fs.INK)
    ax.set_xticks(range(len(K)), [f"{k:g}" for k in K])
    ax.set_yticks(range(len(F)), [f"{100 * f:.0f} %" for f in F])
    ax.set_xlabel("noise level k (σ × k)", fontsize=9, color=fs.INK2)
    ax.set_ylabel("activation", fontsize=9, color=fs.INK2)
    fs.title(ax, "(a) Activation × noise, 2.0 Å", "median worst lifetime error (%), 10 replicates")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelsize=8, colors=fs.INK2)
    # (b), (c) collapse
    for ax, xk, xl, tt in ((axes[1], "chi_total", "total χ = √Σ (ΔI/σ)²  (all delays, all reflections)", "(b) Error vs total χ"),
                           (axes[2], "riso_ratio", "Riso(signal) / Riso(noise)", "(c) Error vs Riso ratio")):
        for c in C:
            g = c["grids"].split("+")[0] if c["grids"] != "occupancy+delays+noise" else "noise"
            ax.plot(c[xk], max(c["median_worst_pct"], 0.3), GRID_MK[g], color=RES_COL[c["d"]], ms=5.5, mec="white", mew=0.8)
        ax.axhline(10, color="#9a9a95", lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(0.3, 3000)
        ax.set_xlabel(xl, fontsize=9, color=fs.INK2)
        ax.set_ylabel("median worst lifetime error (%)", fontsize=9, color=fs.INK2)
        fs.title(ax, tt, "one point per grid cell (median of 10); dashed: 10 %")
        fs.clean(ax)
    hs = [axes[1].plot([], [], "o", color=RES_COL[d], ms=6, label=f"{d:g} Å")[0] for d in RES_COL]
    hs += [axes[1].plot([], [], GRID_MK[g], color="#9a9a95", ms=6, label=lab)[0]
           for g, lab in (("occupancy", "activation grid"), ("delays", "delay grid"), ("noise", "noise grid"),
                          ("occ_noise", "activation × noise"))]
    axes[2].legend(handles=hs, fontsize=7.5, frameon=False, loc="upper right", ncol=2)
    fig.suptitle(f"How good must the data be?  TtCarH, donor errors, {inp}  (activation ≤ 50 %, ≥ 8 delays)",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=INPUTS[0])
    a = ap.parse_args()
    C = cells(load())
    os.makedirs(os.path.join(HERE, "summary"), exist_ok=True)
    with open(os.path.join(HERE, "summary", "cells.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(C[0]))
        w.writeheader()
        w.writerows(C)
    tag = "" if a.input == INPUTS[0] else "_dF_sigma"
    figure(C, a.input, os.path.join(HERE, "summary", f"quality_grid{tag}.png"))
    print(f"{len(C)} rows -> summary/cells.csv, summary/quality_grid{tag}.png")


if __name__ == "__main__":
    main()
