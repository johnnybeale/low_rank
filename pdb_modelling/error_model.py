"""Realistic measurement errors for TtCarH at a chosen resolution.

The manuscript donor path uses the atomic models in wilson/ before noise is
added. The 9S06 parametric calibration below is a separate historical model.

Calibration (9S06, the dark dataset: measured intensities to 2.05 A)
-------------------------------------------------------------------
Per resolution shell (in s^2 = 1/d^2):
  k(s)      scale between measured <I> and our model <|Fcalc|^2>
  a, g, eps error model  sigma(I)^2 = a + g I + (eps I)^2
            (a: background, g: counting, eps: multiplicative / partiality-scaling)

Anisotropy
----------
9S06 diffracts anisotropically (relative B along a*, b*, c* fitted against the
model); this direction-dependent falloff is kept for every simulated crystal.

Resolution <-> B-factor
-----------------------
A crystal "diffracting to d" is one whose outer shell (the top 5 % of s^2 up to
d) has the same <I/sigma> as 9S06 at its own limit (~1.8).  The overall B
change dB that achieves this is solved for (bisection) from the noise-free
intensities; all structure factors are then multiplied by exp(-dB s^2 / 4)
(every atom's B changed by dB).  The error terms keep their calibrated
absolute size (held at the outer-shell values beyond 2.05 A).  Truth maps
must be computed from the same scaled F.

Resolution for CarH: PDB-median crystals (setup_resolution, used by the sweeps)
-------------------------------------------------------------------------------
For a crystal "diffracting to d":
  * signal: every atom's B is shifted so the model's mean B equals the PDB median
    mean B at d (formatted_pdb_table, 83k X-ray entries; pdb_resolution_vs_B.csv,
    ~ 6.0 d^2.2), i.e. dB = B_median(d) - <B_model>;
  * errors: sigma(I)^2 = c_bg (a + g I) + (c_eps eps I)^2 with a, g, eps (and the
    anisotropy) as calibrated on 9S06, and the two factors solved so that the
    simulated data have the PDB-median data quality at d
    (pdb_resolution_vs_isigi.csv): outer-shell <I/sigma> (top 5 % of s^2) and
    overall <I/sigma> equal to the medians of X-ray entries at that resolution.
    c_bg sets the noise floor (resolution limit), c_eps the low-resolution precision.
    The outer shell has priority and c_eps >= 1.  A low PDB-median B at high
    resolution makes the signal fall off gently, so a flat background cannot give
    both targets; there the background is allowed to rise with resolution,
    exp(gamma (s^2 - s^2_outer)), gamma >= 0 (diffuse/solvent scattering and
    partiality errors grow with s).

Simulation
----------
  I = k(s) |F_scaled|^2,  I_obs = I + sigma(I) N(0, 1)
  amplitudes by French-Wilson (acentric/centric Wilson prior, shell mean of I_obs)

Run:  ../.venv/bin/python error_model.py  -> error_model.json, error_model.png (validation)
"""
from __future__ import annotations

import json
import os
import sys
from functools import cache

import gemmi
import numpy as np
import structlog
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from pdb_modelling.wilson import BFactorError, atomic_b  # noqa: E402

log = structlog.get_logger()
CAL_PATH = os.path.join(HERE, "error_model.json")
D_REF = 2.05
N_SHELLS = 20


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def inv_d2(cell, hkl):
    M = np.array(cell.frac.mat.tolist())
    return np.sum((np.asarray(hkl) @ M) ** 2, 1)


def to_asu(hkl, sg):
    asu = gemmi.ReciprocalAsu(sg)
    ops = sg.operations()
    return np.array([asu.to_asu(list(map(int, h)), ops)[0] for h in hkl], dtype=int)


def centric_flags(hkl, sg):
    ops = sg.operations()
    return np.array([ops.is_reflection_centric(list(map(int, h))) for h in hkl])


def load_9s06():
    rb = gemmi.as_refln_blocks(gemmi.cif.read(os.path.join(HERE, "sf_data", "9S06-sf.cif")))[0]
    I = np.array(rb.make_float_array("intensity_meas"))
    sI = np.array(rb.make_float_array("intensity_sigma"))
    hkl = np.array(rb.make_miller_array(), dtype=int)
    ok = np.isfinite(I) & np.isfinite(sI) & (sI > 0)
    return hkl[ok], I[ok], sI[ok], rb.cell, rb.spacegroup


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------
def calibrate():
    import simulate as sim
    hkl_o, I_o, sI_o, cell, sg = load_9s06()
    # model F of the dark state at the data's resolution
    sim.DMIN = D_REF
    st = gemmi.read_structure(os.path.join(HERE, "states_clean", "dark.cif"))
    st.setup_entities()
    hkl_c, fa = sim.f_atoms(st)
    _, fm, _ = sim.f_mask(st)
    Fc = fa + fm
    key = {tuple(h): i for i, h in enumerate(to_asu(hkl_c, sg))}
    hkl_oa = to_asu(hkl_o, sg)
    m = np.array([tuple(h) in key for h in hkl_oa])
    idx = np.array([key[tuple(h)] for h in hkl_oa[m]])
    I, sI, F2 = I_o[m], sI_o[m], np.abs(Fc[idx]) ** 2
    s2 = inv_d2(cell, hkl_o[m])
    # anisotropic falloff: ln(<I>/<F2>) = c - sum_i Bi x_i / 2 over direction-binned groups
    x = (hkl_o[m] / np.array([cell.a, cell.b, cell.c])) ** 2          # h^2 a*^2 ... (orthorhombic)
    u = np.sqrt(x / x.sum(1, keepdims=True))
    bins = np.quantile(s2, np.linspace(0, 1, 13))
    X, y = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sb = (s2 >= lo) & (s2 <= hi)
        for ax in range(3):
            w = sb & (u[:, ax] == u.max(1))
            if w.sum() > 200:
                X.append(x[w].mean(0))
                y.append(np.log(np.mean(I[w]) / np.mean(F2[w])))
    X, y = np.array(X), np.array(y)
    r = least_squares(lambda p: p[0] - X @ p[1:] / 2 - y, [y.mean(), 0, 0, 0])
    b_aniso = r.x[1:] - r.x[1:].mean()                               # traceless, A^2
    F2 = F2 * np.exp(-x @ b_aniso / 2)
    edges = np.quantile(s2, np.linspace(0, 1, N_SHELLS + 1))
    shells = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (s2 >= lo) & (s2 <= hi)
        Ii, si = I[sel], sI[sel]
        k = float(np.mean(Ii) / np.mean(F2[sel]))
        res = lambda p: (np.sqrt(p[0] ** 2 + np.abs(p[1]) * np.clip(Ii, 0, None) + (p[2] * Ii) ** 2) - si) / si
        r = least_squares(res, [np.median(si), 1.0, 0.02])
        shells.append(dict(s2=float(np.mean(s2[sel])), d=float(1 / np.sqrt(np.mean(s2[sel]))), k=k,
                           a=float(r.x[0] ** 2), g=float(abs(r.x[1])), eps=float(abs(r.x[2])),
                           I_over_sig=float(np.mean(Ii / si)), frac_neg=float(np.mean(Ii < 0)),
                           n=int(sel.sum())))
    # Wilson B of the measured data (d < 4.5 A), used as B_REF
    S = np.array([[sh["s2"], np.log(sh["k"] * np.mean(F2[(s2 >= lo) & (s2 <= hi)]))]
                  for sh, lo, hi in zip(shells, edges[:-1], edges[1:])])
    keep = 1 / np.sqrt(S[:, 0]) < 4.5
    b_ref = float(-2 * np.polyfit(S[keep, 0], S[keep, 1], 1)[0])
    top = s2 >= np.quantile(s2, 0.95)
    cal = dict(d_ref=D_REF, b_ref=b_ref, b_aniso=b_aniso.tolist(), n_matched=int(m.sum()),
               outer_i_over_sig=float(np.mean(I[top] / sI[top])), shells=shells)
    json.dump(cal, open(CAL_PATH, "w"), indent=1)
    return cal


def load_cal():
    return json.load(open(CAL_PATH)) if os.path.exists(CAL_PATH) else calibrate()


# --------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------
def b_for_resolution(d, cal):
    """Rough rule only (Wilson-B scaling); solve_dB() is what the simulation uses."""
    return cal["b_ref"] * (d / cal["d_ref"]) ** 2


def solve_dB(F, hkl, cell, d, cal):
    """Overall B change that gives the outer shell (top 5 % of s^2, up to d) the
    calibrated <I/sigma> (9S06 at its limit), from noise-free intensities."""
    s2 = inv_d2(cell, hkl)
    top = s2 >= np.quantile(s2, 0.95)
    base = np.abs(F[top]) ** 2 * scale_factors(hkl[top], cell, 0.0, cal, dB=0.0) ** 2
    target = cal["outer_i_over_sig"]

    def ios(dB):
        I = base * np.exp(-dB * s2[top] / 2)
        return np.mean(I / sigma_I(I, s2[top], cal))
    lo, hi = -150.0, 300.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ios(mid) > target else (lo, mid)
    return 0.5 * (lo + hi)


def _interp(cal, key, s2):
    xs = np.array([sh["s2"] for sh in cal["shells"]])
    ys = np.array([sh[key] for sh in cal["shells"]])
    return np.interp(s2, xs, ys)          # held at the end values outside the calibrated range


def scale_factors(hkl, cell, d, cal, dB=None, F=None):
    """Per-reflection multiplier on complex F:
    sqrt(k(s)) * anisotropic falloff * exp(-dB s^2 / 4).
    dB: overall B change; if None it is solved for resolution d using F
    (the dark structure factors on this hkl set)."""
    hkl = np.asarray(hkl)
    s2 = inv_d2(cell, hkl)
    if dB is None:
        dB = solve_dB(F, hkl, cell, d, cal)
    x = (hkl / np.array([cell.a, cell.b, cell.c])) ** 2
    aniso = np.exp(-x @ np.array(cal["b_aniso"]) / 4)
    return np.sqrt(_interp(cal, "k", s2)) * aniso * np.exp(-dB * s2 / 4)


def sigma_I(I, s2, cal, sig_scale=(1.0, 1.0)):
    """sig_scale = (c_bg, c_eps[, gamma, s2_ref]): factors on the background+counting
    variance and on the multiplicative error; optionally a background that grows
    with resolution as exp(gamma (s^2 - s2_ref)) (= 1 at s2_ref, the outer shell)."""
    a, g, e = (_interp(cal, k, s2) for k in ("a", "g", "eps"))
    c_bg, c_eps = sig_scale[:2]
    grow = np.exp(sig_scale[2] * (s2 - sig_scale[3])) if len(sig_scale) > 2 else 1.0
    return np.sqrt(c_bg * grow * (a + g * np.clip(I, 0, None)) + (c_eps * e * I) ** 2)


PDB_CSV = os.path.join(HERE, "pdb_resolution_vs_B.csv")


def pdb_median_B(d):
    """Median mean B-factor of PDB X-ray entries at resolution d (0.1 A bins, interpolated)."""
    import csv
    rows = list(csv.DictReader(open(PDB_CSV)))
    xs = np.array([float(r["d"]) for r in rows])
    ys = np.array([float(r["B_median"]) for r in rows])
    return float(np.interp(d, xs, ys))


def model_mean_B(state_set="states_clean"):
    st = gemmi.read_structure(os.path.join(HERE, state_set, "dark.cif"))
    b = [a.b_iso for ch in st[0] for r in ch for a in r]
    w = [a.occ for ch in st[0] for r in ch for a in r]
    return float(np.average(b, weights=w))


ISIGI_CSV = os.path.join(HERE, "pdb_resolution_vs_isigi.csv")


def pdb_median_isigi(d):
    """(overall, outer-shell) median <I/sigma> of PDB X-ray entries at resolution d."""
    import csv
    rows = list(csv.DictReader(open(ISIGI_CSV)))
    xs = np.array([float(r["d"]) for r in rows])
    return (float(np.interp(d, xs, [float(r["isigi_overall"]) for r in rows])),
            float(np.interp(d, xs, [float(r["isigi_high"]) for r in rows])))


@cache
def _minimum_native_b(state_set: str) -> float:
    # The historical correction acts on the solvent and all states together.
    import simulate as sim

    minima = [
        float(atomic_b(gemmi.read_structure(os.path.join(HERE, state_set, f"{state}.cif"))).min())
        for state in sim.pop.STATES
    ]
    return min(float(sim.B_SOL), *minima)


def setup_resolution(F_dark, hkl, cell, d, cal, state_set="states_clean"):
    """PDB-median crystal at resolution d (see module docstring).
    Returns dict(B_mean, dB, sig_scale=(c_bg, c_eps), scale, targets) where
    `scale` multiplies the complex F of every state."""
    B_target = pdb_median_B(d)
    dB = B_target - model_mean_B(state_set)
    # For orthorhombic CarH the smallest principal shift is the worst direction.
    minimum = _minimum_native_b(state_set) + dB + np.min(cal["b_aniso"])
    if not np.isfinite(minimum) or minimum <= 0:
        msg = f"Parametric 9S06 correction at {d} Å would give a minimum B of {minimum:g} Å²"
        raise BFactorError(msg)
    scale = scale_factors(hkl, cell, d, cal, dB=dB)
    s2 = inv_d2(cell, hkl)
    I = np.abs(F_dark * scale) ** 2
    top = s2 >= np.quantile(s2, 0.95)
    t_all, t_top = pdb_median_isigi(d)

    s2_ref = float(np.mean(s2[top]))

    def params(p):
        return (float(np.exp(p[0])), float(np.exp(p[1])), float(p[2]), s2_ref)

    def res(p):
        sig = sigma_I(I, s2, cal, params(p))
        return np.array([np.log(np.mean(I / sig) / t_all),             # overall <I/sigma>
                         10 * np.log(np.mean(I[top] / sig[top]) / t_top),  # outer shell (priority)
                         0.02 * p[1], 0.02 * p[2]])                      # prefer c_eps = 1, gamma = 0
    # c_eps >= 1 (never below 9S06), gamma >= 0 (background flat or rising with resolution)
    r = least_squares(res, [np.log(20.0), 0.1, 0.1], bounds=([-np.inf, 0.0, 0.0], [np.inf, np.inf, 50.0]))
    c = params(r.x)
    return dict(B_mean=B_target, dB=dB, sig_scale=c, scale=scale, targets=(t_all, t_top))


def french_wilson(I_obs, sig, s2, centric, n_bins=20, n_grid=120):
    """Posterior mean and sd of F given I_obs ~ N(F^2, sig^2) and a Wilson prior
    with mean intensity Sigma(s) taken from the observed data in resolution bins."""
    edges = np.quantile(s2, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, s2) - 1, 0, n_bins - 1)
    Sig = np.array([max(np.mean(I_obs[b == i]), 1e-6) for i in range(n_bins)])[b]
    Fmax = np.sqrt(np.clip(I_obs, 0, None) + 6 * sig + 3 * Sig)
    x = np.linspace(0, 1, n_grid)[None, :] * Fmax[:, None]           # (n, grid)
    loglik = -0.5 * ((x ** 2 - I_obs[:, None]) / sig[:, None]) ** 2
    prior_a = np.log(np.maximum(x, 1e-30)) - x ** 2 / Sig[:, None]      # acentric: F exp(-F^2/S)
    prior_c = -x ** 2 / (2 * Sig[:, None])                              # centric: exp(-F^2/2S)
    lp = loglik + np.where(centric[:, None], prior_c, prior_a)
    lp -= lp.max(1, keepdims=True)
    w = np.exp(lp)
    w /= w.sum(1, keepdims=True)
    F = (w * x).sum(1)
    sF = np.sqrt(np.clip((w * x ** 2).sum(1) - F ** 2, 0, None))
    return F, sF


def observe(F_scaled, hkl, cell, sg, rng, cal, centric=None, sig_scale=(1.0, 1.0)):
    """One noisy measurement of scaled complex structure factors.
    Returns F_obs, sigF_obs, I_true, I_obs, sigI."""
    s2 = inv_d2(cell, hkl)
    I = np.abs(F_scaled) ** 2
    sig = sigma_I(I, s2, cal, sig_scale)
    I_obs = I + sig * rng.standard_normal(len(I))
    if centric is None:
        centric = centric_flags(hkl, sg)
    F, sF = french_wilson(I_obs, sig, s2, centric)
    return F, sF, I, I_obs, sig


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------
def shell_stats(I, sig, s2, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s2 >= lo) & (s2 <= hi)
        Ii, si = I[m], sig[m]
        q1, q3 = np.quantile(Ii, [0.25, 0.75])
        weak = (Ii > 0) & (Ii < q1)
        out.append(dict(d=float(1 / np.sqrt(np.mean(s2[m]))), i_over_sig=float(np.mean(Ii / si)),
                        weak=float(np.median(si[weak] / Ii[weak])) if weak.any() else np.nan,
                        strong=float(np.median(si[Ii > q3] / Ii[Ii > q3])), neg=float(np.mean(Ii < 0))))
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import figstyle as fs
    import simulate as sim

    cal = calibrate()
    print(f"calibrated on 9S06: {cal['n_matched']} matched reflections, Wilson B_ref = {cal['b_ref']:.1f} A^2, "
          f"anisotropic B (a*, b*, c*) = {np.round(cal['b_aniso'], 1).tolist()}, outer <I/sig> {cal['outer_i_over_sig']:.2f}")
    for sh in cal["shells"][::4] + [cal["shells"][-1]]:
        print(f"  d {sh['d']:.2f} A: k {sh['k']:.3g}  sigma_bg {np.sqrt(sh['a']):.1f}  g {sh['g']:.2f}  "
              f"eps {sh['eps']:.3f}  <I/sig> {sh['I_over_sig']:.1f}")
    hkl_o, I_o, sI_o, cell, sg = load_9s06()
    s2_o = inv_d2(cell, hkl_o)
    edges = np.quantile(s2_o, np.linspace(0, 1, 11))
    real = shell_stats(I_o, sI_o, s2_o, edges)

    # simulated dark dataset at 2.05 A from the cleaned dark model
    rng = np.random.default_rng(0)
    st = gemmi.read_structure(os.path.join(HERE, "states_clean", "dark.cif"))
    st.setup_entities()
    sims = {}
    print(f"  model mean B (cleaned dark) {model_mean_B():.1f} A^2")
    for d in (1.5, 2.0, 2.5, 3.0):
        sim.DMIN = d
        hkl, fa = sim.f_atoms(st)
        _, fm, _ = sim.f_mask(st)
        try:
            su = setup_resolution(fa + fm, hkl, st.cell, d, cal)
        except BFactorError as error:
            log.warning("Skipping invalid parametric model", resolution=d, reason=str(error))
            continue
        Fs = (fa + fm) * su["scale"]
        F, sF, I, I_obs, sig = observe(Fs, hkl, st.cell, sg, rng, cal, sig_scale=su["sig_scale"])
        s2 = inv_d2(st.cell, hkl)
        e = np.quantile(s2, np.linspace(0, 1, 11))
        sims[d] = dict(stats=shell_stats(I_obs, sig, s2, e), F=F, sF=sF, hkl=hkl, B=su["B_mean"], c=su["sig_scale"])
        top = s2 >= np.quantile(s2, 0.95)
        print(f"  PDB-median crystal {d} A: mean B {su['B_mean']:.1f} (dB {su['dB']:+.1f}), "
              f"c_bg {su['sig_scale'][0]:.2f}, c_eps {su['sig_scale'][1]:.2f}, gamma {su['sig_scale'][2]:.1f} | overall <I/sig> "
              f"{np.mean(I_obs / sig):.1f} (PDB {su['targets'][0]:.1f}), outer 5% {np.mean(I_obs[top] / sig[top]):.2f} "
              f"(PDB {su['targets'][1]:.2f}), negative I {np.mean(I_obs < 0):.1%}")
    # same shells as the real data for the like-for-like comparison
    sim.DMIN = 2.05
    hkl, fa = sim.f_atoms(st)
    _, fm, _ = sim.f_mask(st)
    Fs = (fa + fm) * scale_factors(hkl, st.cell, 2.05, cal, dB=0.0)
    _, _, I, I_obs, sig = observe(Fs, hkl, st.cell, sg, np.random.default_rng(1), cal)
    sim205 = shell_stats(I_obs, sig, inv_d2(st.cell, hkl), edges)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    ax = axes[0]
    for rows, lab, col, mk in ((real, "9S06 measured", "#222222", "o"), (sim205, "simulated, 2.05 Å", "#2a78d6", "s")):
        ax.plot([1 / r["d"] ** 2 for r in rows], [r["i_over_sig"] for r in rows], marker=mk, color=col, lw=2,
                label=lab, mec="white")
    ax.set_yscale("log")
    ax.set_xlabel("resolution", fontsize=9, color=fs.INK2)
    ax.set_ylabel("⟨I/σ(I)⟩ per shell", fontsize=9, color=fs.INK2)
    fs.title(ax, "(a) Signal-to-noise vs resolution", "simulated dark (cleaned model) vs real 9S06")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    for rows, lab, col, mk in ((real, "9S06", "#222222", "o"), (sim205, "simulated", "#2a78d6", "s")):
        x = [1 / r["d"] ** 2 for r in rows]
        ax.plot(x, [r["weak"] for r in rows], marker=mk, color=col, lw=2, mec="white", label=f"{lab}: weakest 25%")
        ax.plot(x, [r["strong"] for r in rows], marker=mk, color=col, lw=1.2, ls="--", mec="white",
                label=f"{lab}: strongest 25%")
    ax.set_yscale("log")
    ax.set_xlabel("resolution", fontsize=9, color=fs.INK2)
    ax.set_ylabel("median σ(I)/I", fontsize=9, color=fs.INK2)
    fs.title(ax, "(b) Error depends on intensity within a shell", "weak vs strong reflections")
    ax.legend(fontsize=7.5, frameon=False)
    ax = axes[2]
    cols = {1.5: "#2a78d6", 2.0: "#222222", 2.5: "#eb6834", 3.0: "#1baf7a"}
    for d, s in sims.items():
        ax.plot([1 / r["d"] ** 2 for r in s["stats"]], [r["i_over_sig"] for r in s["stats"]], "o-",
                color=cols[d], lw=2, ms=4, mec="white",
                label=f"{d} Å: mean B {s['B']:.0f} Å²")
    ax.axhline(2.7, color="#9a9a95", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("resolution", fontsize=9, color=fs.INK2)
    ax.set_ylabel("⟨I/σ(I)⟩ per shell", fontsize=9, color=fs.INK2)
    fs.title(ax, "(c) Historical PDB-median model",
             "mean B and ⟨I/σ⟩ (overall, outer shell) = PDB medians at d")
    ax.legend(fontsize=7.5, frameon=False)
    for a in axes:
        ticks = [8, 4, 3, 2.5, 2, 1.75, 1.5]
        a.set_xticks([1 / t ** 2 for t in ticks], [f"{t:g} Å" for t in ticks])
        fs.clean(a)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "error_model.png"), dpi=150)
    print("wrote error_model.png")
    for r, s_ in zip(real, sim205):
        print(f"  shell {r['d']:.2f} A: <I/sig> real {r['i_over_sig']:.1f} sim {s_['i_over_sig']:.1f} | "
              f"weak sig/I real {r['weak']:.2f} sim {s_['weak']:.2f} | strong real {r['strong']:.3f} sim {s_['strong']:.3f} | "
              f"neg real {r['neg']:.1%} sim {s_['neg']:.1%}")


# --------------------------------------------------------------------------
# donor errors: measured sigma(I) of real PDB datasets at the target resolution
# --------------------------------------------------------------------------
# Barends-style "matched" errors, but transferred in Wilson-normalised form:
# for a donor dataset (real deposited I, sigma(I) at resolution d), each
# reflection is described by its relative resolution x = s^2 / s^2_max, its
# normalised intensity E^2 = I / <I>_shell and its normalised error
# sigma / <I>_shell. A simulated reflection takes the normalised error of a
# donor reflection in the same relative-resolution shell and at the same
# intensity rank within the shell (a random pick among the nearest ranks),
# rescaled by the simulated shell mean. The donor's <I/sigma> per shell, its
# error-vs-intensity shape and its resolution cut-off carry over; no
# parametric error terms. Donors: sf_data/donors/donors.json (3 per target
# resolution, chosen from formatted_pdb_table: X-ray, 2,500-15,000 protein
# atoms, <I/sigma> overall and outer shell and mean B near the PDB medians,
# deposited intensities with >= 2 % negative, deposited <I/sigma> within
# 25 % of the header value).
DONOR_DIR = os.path.join(HERE, "sf_data", "donors")
DONOR_SHELLS = 20
DONOR_WINDOW = 12          # random pick among the 2 x 12 donor reflections nearest in rank
_donor_cache = {}


def donors_for(d):
    """PDB ids of the donors for target resolution d (nearest tabulated resolution)."""
    j = json.load(open(os.path.join(DONOR_DIR, "donors.json")))
    key = min(j, key=lambda k: abs(float(k) - d))
    return [x["pdb"] for x in j[key]]


def load_donor(pdb_id):
    """Normalised donor statistics, per relative-resolution shell: sorted E^2 and the
    sigma/<I> of the same reflections, plus summary numbers for validation."""
    if pdb_id in _donor_cache:
        return _donor_cache[pdb_id]
    rb = gemmi.as_refln_blocks(gemmi.cif.read(os.path.join(DONOR_DIR, f"{pdb_id}-sf.cif.gz")))[0]
    I = np.array(rb.make_float_array("intensity_meas"))
    sig = np.array(rb.make_float_array("intensity_sigma"))
    d = np.array(rb.make_d_array())
    ok = np.isfinite(I) & np.isfinite(sig) & (sig > 0) & np.isfinite(d)
    I, sig, s2 = I[ok], sig[ok], 1 / d[ok] ** 2
    x = s2 / s2.max()
    edges = np.quantile(x, np.linspace(0, 1, DONOR_SHELLS + 1))
    shells = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x <= hi)
        mean = np.mean(I[m])
        e2 = I[m] / mean
        order = np.argsort(e2)
        shells.append(dict(e2=e2[order], sn=(sig[m] / mean)[order], i_over_sig=float(np.mean(I[m] / sig[m])),
                           neg=float(np.mean(I[m] < 0))))
    top = x >= np.quantile(x, 0.95)
    out = dict(pdb=pdb_id, d=float(d[ok].min()), edges=edges, shells=shells,
               i_over_sig=float(np.mean(I / sig)), i_over_sig_outer=float(np.mean(I[top] / sig[top])),
               frac_neg=float(np.mean(I < 0)))
    _donor_cache[pdb_id] = out
    return out


class DonorErrors:
    """sigma(I) for one simulated crystal from one donor. Built from the dark (noise-free)
    intensities, so every dataset of the crystal shares the shell means and each reflection
    keeps its donor pick (rank jitter fixed per reflection) -> consistent dark and light errors."""

    def __init__(self, I_dark, s2, donor, rng, scale=1.0):
        self.donor = donor
        self.scale = scale          # noise level: every sigma x scale (~ scale^2 fewer photons)
        x = s2 / s2.max()
        e = donor["edges"].copy()
        e[0], e[-1] = -np.inf, np.inf
        self.shell = np.clip(np.searchsorted(e, x, side="right") - 1, 0, DONOR_SHELLS - 1)
        self.mean = np.zeros(DONOR_SHELLS)
        for k in range(DONOR_SHELLS):
            self.mean[k] = np.mean(I_dark[self.shell == k])
        self.jitter = rng.integers(-DONOR_WINDOW, DONOR_WINDOW + 1, len(I_dark))

    def sigma(self, I):
        sig = np.empty_like(I, dtype=float)
        for k in range(DONOR_SHELLS):
            m = self.shell == k
            sh = self.donor["shells"][k]
            n = len(sh["e2"])
            # rank of each simulated reflection among the donor's E^2 (quantile matching)
            q = np.searchsorted(sh["e2"], I[m] / self.mean[k])
            j = np.clip(q + self.jitter[m], 0, n - 1)
            sig[m] = sh["sn"][j] * self.mean[k]
        return sig * self.scale


def observe_donor(F_scaled, errs, rng, s2, centric):
    """One noisy measurement with donor errors. Returns F_obs, sigF_obs, I_true, I_obs, sigI."""
    I = np.abs(F_scaled) ** 2
    sig = errs.sigma(I)
    I_obs = I + sig * rng.standard_normal(len(I))
    F, sF = french_wilson(I_obs, sig, s2, centric)
    return F, sF, I, I_obs, sig


if __name__ == "__main__":
    main()
