"""Gather the Xtrapol8 light-minus-dark maps into one folder and check them.

Copies xtrapol8_fofo/<fofo>/<name>/x8out/<name>_mFoFo.{mtz,ccp4} to
difference_maps/, writes difference_maps/index.csv (delay, true populations),
and compares each Xtrapol8 FoFo map with an independent calculation
(|F_light| - |F_dark|) exp(i phi_dark) on the same reflections (map CC).

Run:  ../.venv/bin/python collect_fofo.py [--fofo fofo]
"""
import argparse
import csv
import glob
import os
import shutil
import sys

import gemmi
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import populations as pop  # noqa: E402


def iso_stats(log_path):
    """Overall and binned R_iso / cc_iso from an Xtrapol8 log."""
    out, bins, inside = {}, [], False
    for line in open(log_path, errors="replace"):
        if "isomorphism statistics" in line:
            inside, bins = True, []
        elif line.startswith("Overall R_iso"):
            out["R_iso"] = float(line.split("=")[1])
        elif line.startswith("Overall cc_iso"):
            out["CC_iso"] = float(line.split("=")[1])
            inside = False
        elif inside and line.startswith("bin ") and ":" in line:
            p = line.split(":")[1].split()
            bins.append((float(p[0]), float(p[2]), float(p[4]), float(p[5])))  # dmax, dmin, R, CC
    if bins:
        out["R_iso_low"], out["CC_iso_low"] = bins[0][2], bins[0][3]
        out["R_iso_high"], out["CC_iso_high"] = bins[-1][2], bins[-1][3]
        out["low_bin"] = f"{bins[0][0]:.1f}-{bins[0][1]:.2f}"
        out["high_bin"] = f"{bins[-1][0]:.2f}-{bins[-1][1]:.2f}"
    return out


def coef_dict(mtz_path, f="FOFOWT", phi="PHIFOFOWT"):
    m = gemmi.read_mtz_file(mtz_path)
    hkl = np.array(m.make_miller_array(), dtype=int)
    F = np.array(m.column_with_label(f), copy=False)
    P = np.radians(np.array(m.column_with_label(phi), copy=False))
    return {tuple(h): F_ * np.exp(1j * p) for h, F_, p in zip(hkl, F, P)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fofo", default="fofo")
    a = ap.parse_args()
    out = os.path.join(pop.OUT, "difference_maps")
    os.makedirs(out, exist_ok=True)
    z = np.load(os.path.join(pop.OUT, "sf.npz"))
    hkl, Fs, Ft = z["hkl"], z["F_state"], z["F_t"]
    Fd = Fs[0]
    ref = {"t": {f"t{j:02d}_{t:.2e}s": Ft[j] for j, t in enumerate(pop.DELAYS)},
           "state": {f"state_{s}": Fs[i] for i, s in enumerate(pop.STATES) if i}}
    lookup = {**ref["t"], **ref["state"]}
    idx = {tuple(h): i for i, h in enumerate(hkl)}
    rows = []
    for d in sorted(glob.glob(os.path.join(pop.OUT, "xtrapol8_fofo", a.fofo, "*", "x8out"))):
        name = os.path.basename(os.path.dirname(d))
        src = glob.glob(os.path.join(d, f"{name}_mFoFo.mtz"))
        if not src:
            print(f"{name}: no FoFo mtz")
            continue
        for ext in ("mtz", "ccp4"):
            p = os.path.join(d, f"{name}_mFoFo.{ext}")
            if os.path.exists(p):
                shutil.copy(p, os.path.join(out, f"{name}_{a.fofo}.{ext}"))
        # independent check: same reflections, (|F| - |Fd|) exp(i phi_dark)
        x8 = coef_dict(src[0])
        keys = [k for k in x8 if k in idx]
        ii = np.array([idx[k] for k in keys])
        mine = (np.abs(lookup[name][ii]) - np.abs(Fd[ii])) * np.exp(1j * np.angle(Fd[ii]))
        theirs = np.array([x8[k] for k in keys])
        cc = float(np.real(np.vdot(mine, theirs)) / (np.linalg.norm(mine) * np.linalg.norm(theirs)))
        scale = float(np.real(np.vdot(mine, theirs)) / np.vdot(mine, mine).real)
        row = dict(name=name, reflections=len(keys), cc_vs_independent=round(cc, 5), scale=round(scale, 4))
        if name.startswith("t"):
            j = int(name[1:3])
            row["delay_s"] = f"{pop.DELAYS[j]:.3e}"
            for i, s in enumerate(pop.STATES):
                row[f"p_{s}"] = round(float(pop.populations([pop.DELAYS[j]])[i, 0]), 4)
        else:
            s = name.split("_")[1]
            row["delay_s"] = "pure state"
            for i, s2 in enumerate(pop.STATES):
                row[f"p_{s2}"] = 1.0 if s2 == s else 0.0
        row.update(iso_stats(os.path.join(os.path.dirname(d), "run.log")))
        rows.append(row)
        print(f"{name}: {len(keys)} reflections, CC with independent FoFo {cc:.5f}, scale {scale:.3f}")
    cols = ["name", "delay_s"] + [f"p_{s}" for s in pop.STATES] + \
        ["R_iso", "CC_iso", "R_iso_low", "CC_iso_low", "R_iso_high", "CC_iso_high", "low_bin", "high_bin",
         "reflections", "cc_vs_independent", "scale"]
    with open(os.path.join(out, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"copied {len(rows)} datasets to {out}")
    b = rows[0]
    print(f"\n| dataset | delay | dominant state | R_iso | CC_iso | R_iso / CC_iso, {b.get('low_bin')} A "
          f"| R_iso / CC_iso, {b.get('high_bin')} A |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        ps = {s: r[f"p_{s}"] for s in pop.STATES}
        if not pop.DARK_START:
            ps.pop("dark")      # constant 1 - f: report shares of the activated molecules
        dom = max(ps, key=ps.get)
        dominant = f"{dom} ({ps[dom] / max(sum(ps.values()), 1e-9):.0%})"
        print(f"| {r['name']} | {r['delay_s']} | {dominant} | {r.get('R_iso', float('nan')):.4f} | "
              f"{r.get('CC_iso', float('nan')):.4f} | {r.get('R_iso_low', float('nan')):.4f} / {r.get('CC_iso_low', float('nan')):.3f} | "
              f"{r.get('R_iso_high', float('nan')):.4f} / {r.get('CC_iso_high', float('nan')):.3f} |")


if __name__ == "__main__":
    main()
