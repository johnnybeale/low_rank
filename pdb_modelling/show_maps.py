"""Difference-map slices through the cobalamin site of chain A.

Rows: intermediates I1..I5.  Columns:
  true       f (rho_i - rho_dark), from exact complex F (not observable)
  raw Fo-Fo  (|F(t*)| - |F_dark|) exp(i phi_dark) at the delay t* where I_i peaks
  recovered  the method's difference map for I_i, from all 25 delays:
             sum_t W[t, i] dF_t exp(i phi_dark), W = pinv(P_recovered)
Green/red: +/-3 sigma of each map (sigma = rms over the unit cell).
Grey: dark density at 1.5 sigma.  Atoms within 1.2 A of the plane:
black = dark, coloured = intermediate.

Plane: through Co, containing the dark Co->C5' axis and the adenine ring.

Run:  ../.venv/bin/python show_maps.py  -> maps_cobalamin.png
"""
import json
import os
import sys

import gemmi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyse as an  # noqa: E402
import populations as pop  # noqa: E402

COLS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
STEP = 0.15
U_RANGE, V_RANGE = (-5.0, 9.0), (-6.0, 8.0)


def grid_from(hkl, coef, cell, sg, size):
    asu = gemmi.ComplexAsuData(cell, sg, hkl.astype(np.int32), coef.astype(np.complex64))
    return asu.transform_f_phi_to_map(exact_size=size)


def atoms(state, chain="A"):
    st = gemmi.read_structure(os.path.join(HERE, "states", f"{state}.cif"))
    return [(r.name, a.name, np.array(a.pos.tolist())) for r in st[0][chain] for a in r]


def plane():
    dk = atoms("dark")
    co = next(p for r, n, p in dk if r == "B12" and n == "CO")
    c5 = next(p for r, n, p in dk if r == "5AD" and n == "C5'")
    ring = np.mean([p for r, n, p in dk if r == "5AD" and n in ("N9", "C4", "C5", "N7", "C8")], 0)
    u = (c5 - co) / np.linalg.norm(c5 - co)
    v = ring - co - ((ring - co) @ u) * u
    v /= np.linalg.norm(v)
    return co, u, v, np.cross(u, v)


def sample(grid, co, u, v):
    us = np.arange(*U_RANGE, STEP)
    vs = np.arange(*V_RANGE, STEP)
    out = np.empty((len(us), len(vs)))
    for i, a in enumerate(us):
        for j, b in enumerate(vs):
            p = co + a * u + b * v
            out[i, j] = grid.interpolate_value(gemmi.Position(*p))
    return us, vs, out


def main():
    z, cell, sg = an.load()
    hkl, Fs, Ft, P = z["hkl"], z["F_state"], z["F_t"], z["P"]
    size = [int(np.ceil(p / an.SPACING / 2) * 2) for p in (cell.a, cell.b, cell.c)]
    f = pop.F_ACT
    Fd = Fs[0]
    ph = np.exp(1j * np.angle(Fd))
    dF = np.abs(Ft) - np.abs(Fd)
    Pexc = P[1:] / f
    P_found = np.array(json.load(open(os.path.join(pop.OUT, "analysis_cofactor.json")))["cofactor"]["P_found"])
    W = np.linalg.pinv(P_found)                      # (T, 5)
    coef_rec = W.T @ dF                              # (5, nrefl)
    co, u, v, w = plane()

    def sigma_slice(coef):
        g = grid_from(hkl, coef, cell, sg, size)
        s = float(np.array(g, copy=False).std())
        return sample(g, co, u, v)[2] / s

    us, vs, dark = sample(grid_from(hkl, Fd, cell, sg, size), co, u, v)
    dark = dark / float(np.array(grid_from(hkl, Fd, cell, sg, size), copy=False).std())
    dk_atoms = atoms("dark")

    fig, axes = plt.subplots(5, 3, figsize=(10.5, 17))
    titles = ["true difference f(ρᵢ − ρ_dark)\n(not observable)", "raw Fo−Fo at peak delay",
              "recovered (method, all 25 delays)"]
    for i in range(5):
        s_name = pop.STATES[i + 1]
        tpk = int(np.argmax(Pexc[i]))
        maps = [sigma_slice(f * (Fs[i + 1] - Fd)), sigma_slice(dF[tpk] * ph), sigma_slice(coef_rec[i] * ph)]
        st_atoms = atoms(s_name)
        for j, m in enumerate(maps):
            ax = axes[i, j]
            ext = (vs[0], vs[-1], us[0], us[-1])
            ax.contour(vs, us, dark, levels=[1.5], colors="0.75", linewidths=0.6)
            ax.contour(vs, us, m, levels=[3, 5], colors="#1a9e3a", linewidths=[1.0, 1.6])
            ax.contour(vs, us, m, levels=[-5, -3], colors="#d62728", linewidths=[1.6, 1.0])
            for atoms_, style in ((dk_atoms, dict(c="k", s=9)), (st_atoms, dict(facecolors="none",
                                                                                 edgecolors=COLS[i], s=26, lw=1.1))):
                for r, n, p in atoms_:
                    d = p - co
                    if abs(d @ w) < 1.2 and V_RANGE[0] < d @ v < V_RANGE[1] and U_RANGE[0] < d @ u < U_RANGE[1]:
                        ax.scatter(d @ v, d @ u, zorder=3, **style)
            ax.annotate("Co", (0, 0), xytext=(-12, -4), textcoords="offset points", fontsize=7)
            dc5 = next(p for r, n, p in dk_atoms if r == "5AD" and n == "C5'") - co
            ax.annotate("C5′ (dark)", (dc5 @ v, dc5 @ u), xytext=(4, 2), textcoords="offset points", fontsize=7)
            ax.set_xlim(*V_RANGE)
            ax.set_ylim(*U_RANGE)
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            peak = float(np.abs(m).max())
            ax.text(0.02, 0.02, f"max |Δρ| {peak:.1f}σ", transform=ax.transAxes, fontsize=7, color="0.3")
            if i == 0:
                ax.set_title(titles[j], fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{s_name} ({pop.PDB[s_name]})", fontsize=10, color=COLS[i])
            if j == 1:
                td = pop.DELAYS[tpk]
                lab = f"{td * 1e9:.0f} ns" if td < 1e-6 else f"{td * 1e6:.0f} µs" if td < 1e-3 else f"{td * 1e3:.0f} ms"
                ax.text(0.98, 0.02, f"t = {lab}, {Pexc[i, tpk]:.0%} {s_name}", transform=ax.transAxes,
                        fontsize=7, color="0.3", ha="right")
    fig.suptitle("TtCarH chain A, cobalamin site: plane through Co along the dark Co–C5′ axis\n"
                 "green/red ±3σ (thin), ±5σ (thick); grey dark density 1.5σ; "
                 "black dots dark atoms, open circles intermediate atoms (within 1.2 Å of plane)",
                 fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(pop.OUT, "maps_cobalamin.png"), dpi=120)
    print("ok")


if __name__ == "__main__":
    main()
