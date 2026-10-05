"""Toy time-resolved crystallography: does X = A P hold for Fo-Fo data?

Model
-----
A P1 cell holds ~400 carbon-like atoms (B = 20 A^2).  A 12-atom "chromophore"
near the cell centre moves through three photo-intermediates I1 -> I2 -> I3.
Bragg scattering comes from the average unit cell, so at delay t

    F(h, t) = (1 - f) F_dark(h) + f sum_i P_i(t) F_i(h)        (complex, linear)

with f the activation (photo-conversion) fraction.  Only |F| is measured:

    dF(h, t) = |F(h, t)| - |F_dark(h)|                           (Fo - Fo)

which is linear in P only to first order:  dF ~ Re[(F - F_dark) e^{-i phi_dark}].
Difference maps are made the usual way, dRho = FFT^-1[dF e^{i phi_dark}], and
cut out with a mask around the chromophore.  If dF were exactly linear,

    dRho(t) = f sum_i P_i (rho_i - rho_dark) = (A - alpha g) P,
    A = f rho_i,  g = rho_dark,  alpha = f

-- precisely the difference-data model of resolve.py, with alpha = the
activation fraction.

Run:  .venv/bin/python crystal.py  -> results/crystal.json, figures/crystal_*.png
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import lowrank as lr

CELL = np.array([30.0, 34.0, 38.0])  # orthorhombic P1 cell, Angstrom
DMIN = 2.0
B_ISO = 20.0
TIMES = np.logspace(-1.5, 3, 20)     # 20 delays, as in a typical TR-SFX series
RATES = [1.0, 0.03]                  # I1 -> I2 -> I3


# --------------------------------------------------------------------------
# structure
# --------------------------------------------------------------------------
def make_structure(seed=0, n_atoms=400, move_scale=1.0):
    """Atoms (fractional coords) for dark + 3 intermediates.  The chromophore
    (12 atoms at the cell centre) moves by ~0.4, ~1.0 and ~1.5 A x move_scale."""
    rng = np.random.default_rng(seed)
    xyz = []
    while len(xyz) < n_atoms - 12:  # protein: random atoms >= 1.2 A apart, away from centre
        p = rng.uniform(0, 1, 3) * CELL
        if np.linalg.norm(p - CELL / 2) < 7:
            continue
        if xyz and np.min(np.linalg.norm(np.array(xyz) - p, axis=1)) < 1.2:
            continue
        xyz.append(p)
    chrom = CELL / 2 + rng.normal(0, 1.6, (12, 3))
    dark = np.vstack([xyz, chrom])
    n = len(dark)
    idx = np.arange(n - 12, n)
    states = [dark]
    for amp, k in ((0.4, 6), (1.0, 10), (1.5, 12)):
        s = dark.copy()
        moved = idx[:k]
        d = rng.normal(0, 1, (k, 3))
        d = d / np.linalg.norm(d, axis=1, keepdims=True) * amp * move_scale
        s[moved] += d
        states.append(s)
    return [s / CELL for s in states], CELL / 2 / CELL


def hkl_list(dmin=DMIN):
    hmax = np.floor(CELL / dmin).astype(int)
    h, k, l = np.meshgrid(*[np.arange(-m, m + 1) for m in hmax], indexing="ij")
    H = np.stack([h.ravel(), k.ravel(), l.ravel()], 1)
    s2 = np.sum((H / CELL) ** 2, 1)
    keep = (s2 <= 1 / dmin**2) & (s2 > 0)
    H = H[keep]
    # one of each Friedel pair
    key = H[:, 2] * 10**6 + H[:, 1] * 10**3 + H[:, 0]
    H = H[(H[:, 2] > 0) | ((H[:, 2] == 0) & (H[:, 1] > 0)) | ((H[:, 2] == 0) & (H[:, 1] == 0) & (H[:, 0] > 0))]
    return H


def structure_factors(H, frac, Z=6.0, B=B_ISO):
    s2 = np.sum((H / CELL) ** 2, 1)
    f = Z * np.exp(-B * s2 / 4)
    return f * np.exp(2j * np.pi * (H @ frac.T)).sum(1)


# --------------------------------------------------------------------------
# maps
# --------------------------------------------------------------------------
GRID = tuple(int(np.ceil(c / (DMIN / 3) / 2) * 2) for c in CELL)


def fft_map(H, F, F000=0.0):
    """Real density on GRID from one Friedel half of F (Friedel mates added)."""
    G = np.zeros(GRID, complex)
    idx = tuple((H % np.array(GRID)).T)
    G[idx] = F
    idx_m = tuple(((-H) % np.array(GRID)).T)
    G[idx_m] = np.conj(F)
    G[0, 0, 0] = F000
    V = np.prod(CELL)
    return np.real(np.fft.ifftn(G)) * np.prod(GRID) / V


def mask_around(centre_frac, radius=6.0):
    axes = [np.arange(g) / g for g in GRID]
    fx, fy, fz = np.meshgrid(*axes, indexing="ij")
    d = np.stack([fx, fy, fz], -1) - centre_frac
    d -= np.round(d)
    r = np.linalg.norm(d * CELL, axis=-1)
    return r <= radius


# --------------------------------------------------------------------------
# a time-resolved experiment
# --------------------------------------------------------------------------
def simulate(f_act=0.2, noise=0.01, move_scale=1.0, seed=0, n_atoms=400, times=TIMES, noise_dark=None,
             rates=RATES):
    """Returns dict with the Fo-Fo matrix (reflections x delays), difference
    maps in the mask (voxels x delays) and every ground truth needed."""
    rng = np.random.default_rng(1000 + seed)
    states, centre = make_structure(seed, n_atoms, move_scale)
    H = hkl_list()
    Fs = np.array([structure_factors(H, s) for s in states])  # (4, nrefl)
    Fd = Fs[0]
    K = lr.linear_K(rates)
    times = np.asarray(times, float)
    P = lr.populations(K, [1, 0, 0], times)                   # intermediates (3, T)
    Ft = (1 - f_act) * Fd[:, None] + f_act * (Fs[1:].T @ P)   # complex, (nrefl, T)
    # measurement: |F| with Poisson-like errors sigma = noise * sqrt(|F| <|F|>)
    mF = np.abs(Fd).mean()
    sig = lambda F: noise * np.sqrt(np.abs(F) * mF)
    Fobs_t = np.abs(Ft) + sig(Ft) * rng.standard_normal(Ft.shape)
    nd = noise if noise_dark is None else noise_dark
    Fobs_d = np.abs(Fd) + nd / max(noise, 1e-12) * sig(Fd) * rng.standard_normal(Fd.shape)
    dF = Fobs_t - Fobs_d[:, None]
    dF_true = np.abs(Ft) - np.abs(Fd)[:, None]                # noise-free Fo-Fo
    dF_lin = np.real((Ft - Fd[:, None]) * np.exp(-1j * np.angle(Fd))[:, None])  # first order
    phase = np.exp(1j * np.angle(Fd))
    mask = mask_around(centre)
    to_map = lambda D: np.array([fft_map(H, D[:, j] * phase)[mask] for j in range(D.shape[1])]).T
    F000 = 6.0 * len(states[0])
    rho = np.array([fft_map(H, F, F000)[mask] for F in Fs])   # true state maps (4, vox)
    truth_A = f_act * (rho[1:] - rho[0]).T                    # true difference "spectra" (vox, 3)
    return dict(H=H, Fs=Fs, P=P, K=K, t=times, rates=list(rates), f=f_act, noise=noise,
                dF=dF, dF_true=dF_true, dF_lin=dF_lin, sigma_dF=np.sqrt(sig(Fd) ** 2 * 2),
                X_map=to_map(dF), X_map_true=to_map(dF_true), X_map_lin=to_map(dF_lin),
                rho=rho, g=rho[0], truth=dict(A=truth_A, P=P, K=K, p0=np.array([1.0, 0, 0]), t=times),
                mask=mask, snr=float(np.linalg.norm(dF_true) / np.linalg.norm(dF - dF_true)))


def nonlinearity(X, n=3):
    """Fraction of a (noise-free) data matrix outside its best rank-n
    approximation that respects 1^T P = 1, i.e. the part X = A P cannot explain."""
    s = np.linalg.svd(X, compute_uv=False)
    return float(np.sqrt(np.sum(s[n:] ** 2) / np.sum(s ** 2)))


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
def map_cc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def analyse(d, which="X_map", n_random=30, seed=0):
    """Run the methods on one simulated experiment.  which: X_map (noisy Fo-Fo
    maps), X_map_true (noise-free Fo-Fo), X_map_lin (noise-free, first-order)."""
    import resolve as rs
    X, tr, t = d[which], d["truth"], d["t"]
    g = d["g"]
    out = dict(f=d["f"], noise=d["noise"], snr=d["snr"], which=which)
    # constrained kinetic resolution, difference mode, rho_dark as g
    r = rs.resolve(X, t, n=3, p0=[1, 0, 0], g=g, g_floor=1.2 * g.min(), n_random=n_random, seed=seed)
    s = lr.score(tr, r["A"], r["P"])
    perm, _, _ = lr.match(tr["A"].T, r["A"].T)
    # extrapolated intermediate maps rho_i = rho_dark + dRho_i / alpha  (alpha = f)
    ext = [g + r["A"][:, perm[i]] / max(r["alpha"], 1e-6) for i in range(3)]
    out["Constrained kinetic"] = dict(
        err_A=s["err_A"], alpha=r["alpha"], lof=r["lof"], spread=r["spread"],
        rates=r["rates"].tolist(), rate_err=float(np.max(np.abs(np.sort(r["rates"]) - np.sort(d["rates"])) / np.sort(d["rates"]))),
        cc_ext=[map_cc(ext[i], d["rho"][i + 1]) for i in range(3)])
    # earlier methods on the same maps
    tf = lr.target_fit(X, t, lr.linear_K, 2, [1, 0, 0])
    out["Target fit"] = dict(err_A=lr.score(tr, tf["A"], tf["P"])["err_A"])
    m = lr.nmf(X, 3, restarts=5)
    out["NMF"] = dict(err_A=lr.score(tr, m["A"], m["P"])["err_A"])
    # the draft's route: amplitudes (reflections x delays), weighted by 1/sigma
    Xw = d["dF"] / d["sigma_dF"][:, None]
    gf = lr.global_fit(Xw, t, 2)
    out["amplitude_rates"] = gf["rates"].tolist()
    out["amplitude_rank"] = lr.estimate_rank(Xw)
    out["map_rank"] = lr.estimate_rank(X)
    return out


def _job(args):
    f, noise, move, seed, which = args
    d = simulate(f_act=f, noise=noise, move_scale=move, seed=seed)
    o = analyse(d, which=which, seed=seed)
    o.update(move=move, seed=seed, cc_dark=[map_cc(d["rho"][0], d["rho"][i]) for i in (1, 2, 3)],
             nonlin_dF=nonlinearity(d["dF_true"]),
             nonlin_map=nonlinearity(d["X_map_true"]))
    return o


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    jobs = []
    for f in (0.05, 0.1, 0.2, 0.4, 0.8):            # activation sweep
        for which in ("X_map", "X_map_true", "X_map_lin"):
            for seed in (0, 1):
                jobs.append((f, 0.01, 1.0, seed, which))
    for noise in (0.003, 0.03):                       # noise sweep at f = 0.2
        for seed in (0, 1):
            jobs.append((0.2, noise, 1.0, seed, "X_map"))
    for move in (0.5, 2.0):                           # size of structural change at f = 0.4
        for seed in (0, 1):
            jobs.append((0.4, 0.01, move, seed, "X_map"))
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(_job, jobs))
    json.dump(rows, open("results/crystal.json", "w"), indent=1, default=float)
    for r in rows:
        c = r["Constrained kinetic"]
        print(f"f {r['f']:4} noise {r['noise']:5} move {r['move']} {r['which']:10s} seed {r['seed']} SNR {r['snr']:.2f} "
              f"| NEW err {c['err_A']:.3f} alpha {c['alpha']:.3f} kerr {c['rate_err']:.3f} lof {c['lof']:.3f} "
              f"spread {c['spread']:.3f} ccext {np.round(c['cc_ext'], 3).tolist()} "
              f"| TF {r['Target fit']['err_A']:.3f} NMF {r['NMF']['err_A']:.3f} "
              f"| ampl rates {np.round(r['amplitude_rates'], 3).tolist()} rank F/map {r['amplitude_rank']}/{r['map_rank']} "
              f"| nonlin {r['nonlin_dF']:.4f}/{r['nonlin_map']:.4f}")
