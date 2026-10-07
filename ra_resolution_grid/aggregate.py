#!/usr/bin/env python3
"""Collect results/<grid>/task_*.json into summary tables and heat maps.

Run after (or during) the array job:
  python aggregate.py
Writes:
  summary/all_runs.csv          one row per finished run
  summary/grid_summary.csv      per grid point: n, median and IQR of each metric,
                                fraction of replicates with every lifetime within 10 %
  summary/res_x_delays.png, summary/res_x_activation.png
"""
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "pdb_modelling"))
import run_grid as rg  # noqa: E402

OUT = os.path.join(HERE, "summary")
METRICS = ["life_err_pct", "pop_err", "dmap_cc", "oracle_cc", "ext_cc", "dark_cc", "snr_dF",
           "r_iso_obs_max", "nonlin", "rank_gd"]


def load():
    rows = []
    for p in glob.glob(os.path.join(HERE, "results", "*", "task_*.json")):
        r = json.load(open(p))
        if r.get("status") == "ok":
            rows.append(r)
    return rows


def summarise(rows):
    out = []
    for grid, ykey in (("res_x_delays", "n_delays"), ("res_x_activation", "f")):
        g = [r for r in rows if r["grid"] == grid]
        for d in sorted({r["dmin"] for r in g}):
            for y in sorted({r[ykey] for r in g if r["dmin"] == d}):
                rr = [r for r in g if r["dmin"] == d and r[ykey] == y]
                row = dict(grid=grid, dmin=d, **{ykey: y}, n=len(rr),
                           frac_reliable=float(np.mean([r["life_err_pct"] < 10 for r in rr])))
                for m in METRICS:
                    v = np.array([r[m] for r in rr if m in r], float)
                    if len(v):
                        row[f"{m}_median"] = float(np.median(v))
                        row[f"{m}_q1"] = float(np.percentile(v, 25))
                        row[f"{m}_q3"] = float(np.percentile(v, 75))
                out.append(row)
    return out


def heatmaps(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("frac_reliable", "replicates with every lifetime within 10 %", "Blues", (0, 1), "{:.0%}"),
              ("life_err_pct_median", "median worst lifetime error (%)", "Oranges", None, "{:.0f}"),
              ("dmap_cc_median", "median difference-map CC (worst state)", "Blues", (0, 1), "{:.2f}"),
              ("ext_cc_median", "median extrapolated-map CC (worst state)", "Blues", (0, 1), "{:.2f}")]
    for grid, ykey, ylab, yfmt in (("res_x_delays", "n_delays", "number of delays", "{:g}"),
                                   ("res_x_activation", "f", "activation fraction", "{:.0%}")):
        s = [r for r in summary if r["grid"] == grid]
        if not s:
            continue
        ds = sorted({r["dmin"] for r in s})
        ys = sorted({r[ykey] for r in s})
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.8))
        for ax, (key, title, cmap, lim, fmt) in zip(axes, panels):
            Z = np.full((len(ys), len(ds)), np.nan)
            for r in s:
                if key in r:
                    Z[ys.index(r[ykey]), ds.index(r["dmin"])] = r[key]
            if key == "life_err_pct_median":
                Zp = np.log10(np.clip(Z, 0.5, 1e4))
                im = ax.imshow(Zp, cmap=cmap, aspect="auto", origin="lower", vmin=0, vmax=3)
            else:
                im = ax.imshow(Z, cmap=cmap, aspect="auto", origin="lower", vmin=lim[0], vmax=lim[1])
            for i in range(len(ys)):
                for j in range(len(ds)):
                    if np.isfinite(Z[i, j]):
                        dark = (Zp[i, j] > 1.5) if key == "life_err_pct_median" else (Z[i, j] > 0.6)
                        ax.text(j, i, fmt.format(Z[i, j]), ha="center", va="center", fontsize=7.5,
                                color="white" if dark else "black")
            ax.set_xticks(range(len(ds)), [f"{d:g}" for d in ds])
            ax.set_yticks(range(len(ys)), [yfmt.format(y) for y in ys])
            ax.set_xlabel("resolution (Å)")
            ax.set_ylabel(ylab)
            ax.set_title(title, fontsize=9.5, loc="left")
            ax.invert_xaxis()
        n = sorted({r["n"] for r in s})
        fig.suptitle(f"{grid}: TtCarH with realistic errors (PDB-median crystal at each resolution); "
                     f"replicates per point: {n[0]}–{n[-1]}", fontsize=10.5, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(os.path.join(OUT, f"{grid}.png"), dpi=150)
        plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = load()
    tasks = rg.task_table()
    print(f"{len(rows)} of {len(tasks)} runs finished")
    if not rows:
        return
    keys = sorted({k for r in rows for k in r if not isinstance(r[k], (list, dict))})
    with open(os.path.join(OUT, "all_runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["task"]))
    summary = summarise(rows)
    keys = sorted({k for r in summary for k in r}, key=lambda k: (k not in ("grid", "dmin", "n_delays", "f", "n"), k))
    with open(os.path.join(OUT, "grid_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)
    heatmaps(summary)
    print("wrote summary/all_runs.csv, summary/grid_summary.csv and heat maps")


if __name__ == "__main__":
    main()
