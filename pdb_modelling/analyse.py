"""Analyse the simulated TtCarH Fo-Fo series (no errors) with the
constrained kinetic method.

Data the method sees (as in an experiment):
  |F(t)| for 25 delays, |F_dark|, and phases from the dark model.
  dRho(t) = FFT[(|F(t)| - |F_dark|) exp(i phi_dark)], cut out with a mask.
Ground truth (only for scoring): populations, complex F of every state, and the
state maps rho_i.

Masks: 'cofactor' = within 6 A of the B12 / 5'-deoxyadenosine atoms of all four
chains (dark model); 'protein' = within 2 A of any atom of any state.

Run:  ../.venv/bin/python analyse.py  -> analysis.json, analysis.png
"""
import json
import os
import sys

import gemmi
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import lowrank as lr  # noqa: E402
import populations as pop  # noqa: E402
import resolve as rs  # noqa: E402

SPACING = 0.5  # map grid, A


def load():
    z = np.load(os.path.join(pop.OUT, "sf.npz"))
    cell = gemmi.UnitCell(*z["cell"])
    sg = gemmi.find_spacegroup_by_name(str(z["sg"]))
    return z, cell, sg


def grid_size(cell, sg):
    g = gemmi.FloatGrid()
    g.setup_from(gemmi.Structure(), spacing=SPACING) if False else None
    size = [int(np.ceil(p / SPACING)) for p in (cell.a, cell.b, cell.c)]
    # FFT-friendly sizes compatible with the space group
    return [gemmi.good_grid_size([s], denser=True, sg=sg)[0] if hasattr(gemmi, "good_grid_size") else s
            for s in size]


def to_map(hkl, F, cell, sg, size, F000=0.0):
    asu = gemmi.ComplexAsuData(cell, sg, hkl.astype(np.int32), F.astype(np.complex64))
    g = asu.transform_f_phi_to_map(exact_size=size)
    a = np.array(g, copy=True)
    if F000:
        a += F000 / cell.volume
    return a


def make_masks(size, cell):
    dark = gemmi.read_structure(os.path.join(HERE, "states", "dark.cif"))
    out = {}
    for name, sel, radius, structs in (
            ("cofactor", lambda r: r.name in ("B12", "5AD"), 6.0, ["dark"]),
            ("protein", lambda r: not r.is_water(), 2.0, pop.STATES)):
        g = gemmi.Int8Grid(*size)
        g.set_unit_cell(cell)
        for s in structs:
            st = gemmi.read_structure(os.path.join(HERE, "states", f"{s}.cif"))
            for ch in st[0]:
                for r in ch:
                    if sel(r):
                        for a in r:
                            g.set_points_around(a.pos, radius, 1)
        out[name] = np.array(g, copy=False).astype(bool)
    return out


def main():
    z, cell, sg = load()
    hkl, Fs, Ft, P, t = z["hkl"], z["F_state"], z["F_t"], z["P"], z["delays"]
    f = pop.F_ACT
    size = [int(np.ceil(p / SPACING / 2) * 2) for p in (cell.a, cell.b, cell.c)]
    Fd = Fs[0]
    ph = np.exp(1j * np.angle(Fd))
    dF = np.abs(Ft) - np.abs(Fd)                          # (T, nrefl) Fo-Fo amplitudes
    dF_lin = np.real((Ft - Fd) * np.conj(ph))             # first-order projection (control)
    masks = make_masks(size, cell)
    rho = np.array([to_map(hkl, F, cell, sg, size) for F in Fs])     # state maps (truth)
    res = dict(n_reflections=int(len(hkl)), grid=size)
    kin = pop.KIN_STATES                                   # [dark*,] I1..I5
    n_kin = len(kin)
    Pkin = pop.activated(t)                                # activated molecules, sum to 1
    inter = [i for i, s in enumerate(kin) if s != "dark*"]
    Pexc = Pkin[inter]                                     # I1..I5
    only = sys.argv[1:] or list(masks)
    for mname, m in masks.items():
        if mname not in only:
            continue
        X = np.array([to_map(hkl, d * ph, cell, sg, size)[m] for d in dF]).T          # (vox, T)
        Xlin = np.array([to_map(hkl, d * ph, cell, sg, size)[m] for d in dF_lin]).T
        Xtrue = np.array([to_map(hkl, F - Fd, cell, sg, size)[m] for F in Ft]).T       # complex diff (unobservable)
        g = rho[0][m]
        truth = dict(A=f * (rho[1:, m] - rho[0][m]).T, P=Pexc, K=None)
        sv = {k: (np.linalg.svd(v, compute_uv=False) / np.linalg.svd(v, compute_uv=False)[0]).tolist()
              for k, v in (("Fo-Fo maps", X), ("first-order maps", Xlin), ("true complex differences", Xtrue))}
        sv["Fo-Fo amplitudes"] = (np.linalg.svd(dF.T, compute_uv=False) /
                                  np.linalg.svd(dF.T, compute_uv=False)[0]).tolist()
        r = rs.resolve(X, t, n=n_kin, p0=np.eye(n_kin)[0], g=g, g_floor=1.2 * g.min(), n_random=12,
                       max_rows=8000)
        s = lr.score(truth, r["A"], r["P"])
        perm, _, _ = lr.match(truth["A"].T, r["A"].T)
        ext = [g + r["A"][:, perm[i]] / max(r["alpha"], 1e-9) for i in range(5)]
        cc = lambda a, b: float(np.corrcoef(a, b)[0, 1])
        tf = lr.target_fit(X, t, lr.linear_K, n_kin - 1, np.eye(n_kin)[0])
        rest = [j for j in range(n_kin) if j not in list(perm)]   # the dark* component, if any
        P_all = np.vstack([r["P"][rest], r["P"][perm]]) if rest else r["P"][perm]
        res[mname] = dict(
            voxels=int(m.sum()), singular_values=sv,
            lifetimes_true=sorted((([pop.TAU_FORM] if pop.DARK_START else []) + list(pop.LIFETIMES))), lifetimes_found=sorted((1 / r["rates"]).tolist()),
            alpha=r["alpha"], alpha_over_f=r["alpha"] / f, err_A=s["err_A"], cos_P=s["cos_P"],
            spread=r["spread"], lof=r["lof"],
            cc_ext=[cc(ext[i], rho[i + 1][m]) for i in range(5)],
            cc_dark=[cc(rho[0][m], rho[i + 1][m]) for i in range(5)],
            P_found=r["P"][perm].tolist(), P_found_all=P_all.tolist(), kin_states=kin, err_A_target_fit=lr.score(truth, tf["A"], tf["P"])["err_A"],
            candidates=r["candidates"][:3])
        print(f"== mask {mname}: {m.sum()} voxels")
        for k, v in sv.items():
            print(f"   singular values {k:26s}", np.round(v[:8], 5))
        print(f"   lifetimes true  {np.round(sorted(([pop.TAU_FORM] if pop.DARK_START else []) + list(pop.LIFETIMES)), 12)}")
        print(f"   lifetimes found {np.round(sorted(1 / r['rates']), 12)}")
        print(f"   alpha/f {r['alpha'] / f:.3f}  diff-map err {s['err_A']:.3f} (target fit {res[mname]['err_A_target_fit']:.3f})  "
              f"kinetics cos {s['cos_P']:.4f}  spread {r['spread']:.3f}")
        print(f"   CC extrapolated vs true: {np.round(res[mname]['cc_ext'], 3)}  dark vs true: {np.round(res[mname]['cc_dark'], 3)}")
        print(f"   top candidates: {[(c['name'], round(c['infeas'], 4)) for c in r['candidates'][:3]]}")
    tag = "_".join(only)
    json.dump(res, open(os.path.join(pop.OUT, f"analysis_{tag}.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
