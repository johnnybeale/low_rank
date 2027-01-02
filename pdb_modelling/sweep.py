"""Perfect-data sweeps on TtCarH: number of delays, activation, resolution.

Baseline: cleaned models (states_clean/), kinetics start dark (formation 1 ns),
28 log-spaced delays 100 ps - 100 ms, 1.5 A, activation 0.3, cofactor mask.
Each sweep varies one parameter.  Data are exact (no measurement errors):
F(t) = sum_i p_i(t) F_i, which equals Fcalc of the ensemble model
(checked to 5e-7 in simulate.py), so ensembles/MTZ files are not written.

Scorecard per point (cofactor mask, worst intermediate where per-state):
  life_err_pct   worst-step lifetime error, % (from |log10(found/true)|)
  pop_err        largest |population error| over delays and states (fraction)
  dmap_cc        difference-map CC with the true f(rho_i - rho_dark), worst state
  oracle_cc      the same CC for the best maps possible from these Fo-Fo data
                 (true populations, X pinv(P_true)), worst state
  efficiency     dmap_cc / oracle_cc per state, worst state (1 = method at the Fo-Fo limit)
  ext_cc         extrapolated-map CC with the true intermediate, worst state
  dark_cc        CC of the dark map with the true intermediate (baseline), same state
descriptors:
  r_iso_max      R_iso = sum | |F(t)| - |F_dark| | / sum |F_dark|, largest over delays
  nonlin         sigma_6 / sigma_5 of the Fo-Fo map matrix (5 intermediates)

Run:  ../.venv/bin/python sweep.py [delays|activation|resolution ...] [--jobs 4]
Output: sweeps/scorecard.csv, sweeps/<sweep>.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import TypeAlias

os.environ.setdefault("DARK_START", "1")
os.environ.setdefault("STATE_SET", "states_clean")
os.environ.setdefault("F_ACT", "1.0")       # only selects pop.OUT; sweeps pass f explicitly

import gemmi  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import analyse as an  # noqa: E402
import error_model as em  # noqa: E402
import lowrank as lr  # noqa: E402
import populations as pop  # noqa: E402
import resolve as rs  # noqa: E402
import simulate as sim  # noqa: E402
from pdb_modelling.wilson import BFactorError, BModel, Calibration, calibration  # noqa: E402
from pdb_modelling.wilson.settings import BANDS, DONOR_SEED_OFFSET, STATE_SET  # noqa: E402

BASE = dict(n_delays=28, f=0.3, dmin=1.5)
SWEEPS = {
    "delays": ("n_delays", [6, 7, 8, 9, 10, 12, 15, 20, 28, 40]),
    "activation": ("f", [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]),
    "resolution": ("dmin", [1.5, 1.8, 2.0, 2.3, 2.6, 3.0]),
    "activation_noisy": ("f", [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]),
    "delays_noisy": ("n_delays", [6, 7, 8, 9, 10, 12, 15, 20, 28, 40]),
    "resolution_noisy": ("dmin", [1.5, 1.8, 2.0, 2.3, 2.6, 3.0]),
}
NOISY = {"activation_noisy", "delays_noisy", "resolution_noisy"}
OUTDIR = os.path.join(HERE, "sweeps")
StateFactors: TypeAlias = tuple[
    NDArray[np.int64], NDArray[np.complex128], gemmi.UnitCell, gemmi.SpaceGroup
]


@lru_cache(maxsize=len(BANDS) * len(BModel))
def _state_sf(
    dmin: float, state_set: str, states: tuple[str, ...], treatment: Calibration | None
) -> StateFactors:
    if treatment is not None and (state_set != STATE_SET or treatment.resolution != dmin):
        msg = f"Calibration {treatment} does not apply to {state_set} at {dmin} Å"
        raise BFactorError(msg)
    factors = []
    reference = None
    for state in states:
        structure = gemmi.read_structure(os.path.join(HERE, state_set, f"{state}.cif"))
        structure.setup_entities()
        model = structure if treatment is None else treatment.apply(structure)
        indices, atomic = sim.f_atoms(model, resolution=dmin)
        solvent_indices, solvent, _ = sim.f_mask(structure, resolution=dmin)
        if reference is None:
            reference = indices
            cell = structure.cell
            group = structure.find_spacegroup()
        if not np.array_equal(indices, solvent_indices) or not np.array_equal(indices, reference):
            msg = f"Mismatched Miller indices for {state} at {dmin} Å"
            raise BFactorError(msg)
        factors.append(atomic + solvent)
    if reference is None or group is None:
        msg = f"Missing states or space group for {state_set}"
        raise BFactorError(msg)
    combined = np.stack(factors)
    reference.setflags(write=False)
    combined.setflags(write=False)
    return reference, combined, cell, group


def state_sf(dmin: float, *, treatment: Calibration | None = None) -> StateFactors:
    """Calculate six complex structure factors with a common atomic B treatment.

    Omitting the treatment retains the native, error-free reference. The cache
    distinguishes both the model and its fitted numerical parameter.
    """
    return _state_sf(dmin, pop.STATE_SET, tuple(pop.STATES), treatment)


def diffraction_model(
    dmin: float, *, noise: bool | str, b_model: str | None = None
) -> tuple[StateFactors, dict[str, str | float]]:
    """Select a positive model for donor measurements or a matched noiseless control."""
    if not isinstance(noise, bool) and noise != "donor":
        msg = f"Expected True, False or 'donor' for noise, got {noise!r}"
        raise BFactorError(msg)
    if noise == "donor" or b_model is not None:
        if noise not in ("donor", False):
            msg = "Wilson models cannot be mixed with the parametric 9S06 correction"
            raise BFactorError(msg)
        model = BModel.UNIFORM if b_model is None else BModel(b_model)
        treatment = calibration(dmin, model=model)
        mean = treatment.value
        if model is BModel.PROPORTIONAL:
            mean *= em.model_mean_B(STATE_SET)
        return state_sf(dmin, treatment=treatment), {
            "b_model": model.value, "b_parameter": treatment.value, "B_mean": mean,
        }
    return state_sf(dmin), {}


def simulate_data(params, seed=0):
    """Structure factors, kinetics and (optionally noisy) measurements for one experiment.
    params: n_delays, f, dmin, noise = False | True (parametric 9S06 model, PDB-median
    crystal) | "donor" (measured errors of a real PDB dataset at dmin, error_model.DonorErrors;
    replicate `seed` uses donor seed % 3). b_model selects "uniform" (default for donors)
    or "proportional"; omit it with noise=False for the original native model.
    Optional noise_scale (donor only: every sigma x k)
    and noise_scale_dark (the dark's k, default noise_scale; e.g. interleaved collection); optional sys_err (relative
    error in |F| per reflection, drawn independently for every dataset and not included in sigma: systematic
    differences such as scaling, partiality or non-isomorphism; default 0); optional t (the delays in s, instead of
    n_delays log-spaced from 0.1 ns to 0.1 s). The dark is measured once and its noise is shared
    by every difference; each delay is measured independently; amplitudes by French-Wilson.
    Returns a dict; measured arrays (F_obs, I_obs, sigma) only when noisy."""
    n_delays, f, dmin = params["n_delays"], params["f"], params["dmin"]
    noise = params.get("noise", False)
    (hkl, Fs, cell, sg), extra = diffraction_model(
        dmin, noise=noise, b_model=params.get("b_model")
    )
    s2 = em.inv_d2(cell, hkl)
    if noise == "donor":
        donors = em.donors_for(dmin)
        donor = donors[seed % len(donors)]
        extra["donor"] = donor
    elif noise:
        cal = em.load_cal()
        su = em.setup_resolution(Fs[0], hkl, cell, dmin, cal, state_set=pop.STATE_SET)
        Fs = Fs * su["scale"][None, :]
        extra.update(B_mean=su["B_mean"], c_bg=su["sig_scale"][0], c_eps=su["sig_scale"][1],
                     gamma=su["sig_scale"][2])
    t = np.asarray(params["t"], float) if "t" in params else np.logspace(-10, -1, n_delays)   # optional given delays
    Pkin = pop.activated(t)                                   # (6, T): dark*, I1..I5
    Pall = np.vstack([(1 - f) + f * Pkin[0], f * Pkin[1:]])  # occupancies of all molecules
    Ft = Pall.T @ Fs                                          # (T, nrefl), exact
    Fd = Fs[0]
    D = dict(hkl=hkl, Fs=Fs, cell=cell, sg=sg, s2=s2, t=t, Pkin=Pkin, Ft=Ft, Fd=Fd, noise=bool(noise), extra=extra)
    if noise:
        rng = np.random.default_rng(seed=DONOR_SEED_OFFSET + seed)
        centric = em.centric_flags(hkl, sg)
        if noise == "donor":
            k_light = params.get("noise_scale", 1.0)
            k_dark = params.get("noise_scale_dark", k_light)
            errs = em.DonorErrors(np.abs(Fd) ** 2, s2, em.load_donor(donor), rng, scale=k_dark)
            extra.update(noise_scale=k_light, noise_scale_dark=k_dark)

            def obs(F, k):
                errs.scale = k
                return em.observe_donor(F, errs, rng, s2, centric)
        else:
            k_light = k_dark = None
            obs = lambda F, k: em.observe(F, hkl, cell, sg, rng, cal, centric, su["sig_scale"])
        sys_err = params.get("sys_err", 0.0)
        if sys_err:                       # separate generator: the counting-noise draws are unchanged
            rng_sys = np.random.default_rng(5000 + seed)
            _obs = obs
            obs = lambda F, k: _obs(F * (1 + sys_err * rng_sys.standard_normal(F.shape)), k)
            extra.update(sys_err=sys_err)
        od = obs(Fd, k_dark)
        ot = [obs(F, k_light) for F in Ft]
        D.update(Fd_obs=od[0], Id_obs=od[3], sigI_d=od[4], sigF_d=od[1],
                 Ft_obs=np.array([o[0] for o in ot]), It_obs=np.array([o[3] for o in ot]),
                 sigI_t=np.array([o[4] for o in ot]), sigF_t=np.array([o[1] for o in ot]))
        D["Fd_obs2"] = obs(Fd, k_dark)[0]   # second, independent dark measurement (noise-only Riso); drawn last
    return D


def run_point(params, seed=0):
    """One simulated experiment (simulate_data) analysed as Fo-Fo maps, and its scorecard.
    params: n_delays, f, dmin, noise (False | True | "donor", see simulate_data).
    Truth maps use the same structure factors as the data."""
    n_delays, f, dmin = params["n_delays"], params["f"], params["dmin"]
    D = simulate_data(params, seed)
    hkl, Fs, cell, sg, t, Pkin, Ft, Fd = (D[k] for k in ("hkl", "Fs", "cell", "sg", "t", "Pkin", "Ft", "Fd"))
    extra = D["extra"]
    ph = np.exp(1j * np.angle(Fd))                            # phases from the dark model
    dF_true = np.abs(Ft) - np.abs(Fd)
    if D["noise"]:
        dF = D["Ft_obs"] - D["Fd_obs"][None, :]
        extra["snr_dF"] = float(np.linalg.norm(dF_true) / np.linalg.norm(dF - dF_true))
        extra["r_iso_obs_max"] = float(np.max(np.sum(np.abs(dF), 1) / np.sum(D["Fd_obs"])))
    else:
        dF = dF_true
    spacing = dmin / 3
    size = [int(np.ceil(p / spacing / 2) * 2) for p in (cell.a, cell.b, cell.c)]
    an.SPACING = spacing
    m = an.make_masks(size, cell)["cofactor"]
    rho = np.array([an.to_map(hkl, F, cell, sg, size)[m] for F in Fs])
    X = np.array([an.to_map(hkl, d * ph, cell, sg, size)[m] for d in dF]).T
    g = rho[0]
    A_true = f * (rho[1:] - rho[0]).T                         # (vox, 5)

    r = rs.resolve(X, t, n=6, p0=np.eye(6)[0], g=g, g_floor=1.2 * g.min(),
                   n_random=12, max_rows=8000, seed=seed)
    extra.update(lof=float(r["lof"]), spread=float(r["spread"]), rank_gd=int(lr.estimate_rank(X)))
    perm, _, _ = lr.match(A_true.T, r["A"].T)                 # 5 of the 6 recovered components
    rest = [j for j in range(6) if j not in list(perm)]
    P_found = np.vstack([r["P"][rest], r["P"][perm]])         # ordered dark*, I1..I5
    cc = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    dmap = [cc(r["A"][:, perm[i]], A_true[:, i]) for i in range(5)]
    A_or = X @ np.linalg.pinv(Pkin)                            # best maps from these data
    oracle = [cc(A_or[:, i + 1], A_true[:, i]) for i in range(5)]
    alpha = max(r["alpha"], 1e-9)
    ext = [cc(g + r["A"][:, perm[i]] / alpha, rho[i + 1]) for i in range(5)]
    dark = [cc(rho[0], rho[i + 1]) for i in range(5)]
    tau_true = np.array(sorted([pop.TAU_FORM] + list(pop.LIFETIMES)))
    tau_found = np.array(sorted(1 / r["rates"]))
    lerr = np.abs(np.log10(tau_found / tau_true))
    sv = np.linalg.svd(X, compute_uv=False)
    worst = int(np.argmin(dmap))
    eff = [dmap[i] / oracle[i] for i in range(5)]
    steps = ["dark→I1", "I1→I2", "I2→I3", "I3→I4", "I4→I5"]
    return dict(
        **{k: v for k, v in params.items() if k not in extra},
        seed=seed, n_reflections=int(len(hkl)), voxels=int(m.sum()),
        life_err_pct=float(100 * (10 ** lerr.max() - 1)), life_worst_step=steps[int(np.argmax(lerr))],
        life_found=tau_found.tolist(), life_true=tau_true.tolist(),
        pop_err=float(np.abs(P_found - Pkin).max()),
        dmap_cc=float(min(dmap)), dmap_cc_state=f"I{worst + 1}", dmap_cc_all=dmap,
        oracle_cc=float(min(oracle)), oracle_cc_all=oracle,
        efficiency=float(min(eff)),
        ext_cc=float(min(ext)), ext_cc_all=ext, dark_cc=float(dark[int(np.argmin(ext))]), dark_cc_all=dark,
        alpha_over_f=float(r["alpha"] / f),
        r_iso_max=float(np.max(np.sum(np.abs(dF_true), 1) / np.sum(np.abs(Fd)))), **extra,
        nonlin=float(sv[5] / sv[4]),
    )


def _job(args):
    sweep, params, seed = args
    try:
        out = run_point(params, seed=seed)
    except Exception as e:  # noqa: BLE001 -- keep a long run going; record the failure
        return dict(sweep=sweep, seed=seed, **params, error=repr(e))
    out["sweep"] = sweep
    print(f"[{sweep}] seed {seed} {params}: life {out['life_err_pct']:.1f}% ({out['life_worst_step']}), "
          f"pop {out['pop_err']:.3f}, dmap {out['dmap_cc']:.3f} / oracle {out['oracle_cc']:.3f}, "
          f"ext {out['ext_cc']:.3f} (dark {out['dark_cc']:.3f}), Riso {out['r_iso_max']:.3f}, "
          f"nonlin {out['nonlin']:.3f}, LOF {out['lof']:.3f}, spread {out['spread']:.3f}, rank {out['rank_gd']}"
          + (f", S/N(dF) {out['snr_dF']:.2f}, Riso_obs {out['r_iso_obs_max']:.3f}" if "snr_dF" in out else ""),
          flush=True)
    return out


COLS = ["sweep", "seed", "n_delays", "f", "dmin", "noise", "donor", "snr_dF", "r_iso_obs_max", "lof", "spread", "rank_gd",
        "B_mean", "life_err_pct", "life_worst_step", "pop_err", "dmap_cc",
        "dmap_cc_state", "oracle_cc", "efficiency", "ext_cc", "dark_cc", "alpha_over_f", "r_iso_max",
        "nonlin", "n_reflections", "voxels"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweeps", nargs="*", default=list(SWEEPS))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=1, help="replicates per point (noisy sweeps)")
    a = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    # results are appended to <sweep>.jsonl as they finish; a rerun skips finished runs
    done = set()
    for s in a.sweeps:
        p = os.path.join(OUTDIR, f"{s}.jsonl")
        if os.path.exists(p):
            for line in open(p):
                r = json.loads(line)
                if "error" not in r:
                    done.add((s, r[SWEEPS[s][0]], r["seed"]))
    jobs = []
    for s in a.sweeps:
        key, values = SWEEPS[s]
        for v in values:
            for seed in range(a.seeds if s in NOISY else 1):
                if (s, v, seed) not in done:
                    jobs.append((s, {**BASE, key: v, "noise": s in NOISY}, seed))
    # group by resolution so each worker's structure-factor cache is reused
    jobs.sort(key=lambda j: (j[1]["dmin"], j[2]))
    print(f"{len(jobs)} runs to do ({len(done)} already done)", flush=True)
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            with open(os.path.join(OUTDIR, f"{r['sweep']}.jsonl"), "a") as fh:
                fh.write(json.dumps(r, default=float) + "\n")
            if "error" in r:
                print(f"[{r['sweep']}] FAILED seed {r['seed']}: {r['error']}", flush=True)
    rows = []
    for s in a.sweeps:
        p = os.path.join(OUTDIR, f"{s}.jsonl")
        rs_ = [json.loads(line) for line in open(p)] if os.path.exists(p) else []
        rs_ = [r for r in rs_ if "error" not in r]
        json.dump(rs_, open(os.path.join(OUTDIR, f"{s}.json"), "w"), indent=1, default=float)
        rows += rs_
    # merge into the scorecard (keep rows of sweeps not rerun)
    path = os.path.join(OUTDIR, "scorecard.csv")
    old = [r for r in csv.DictReader(open(path))] if os.path.exists(path) else []
    old = [r for r in old if r["sweep"] not in a.sweeps]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(old + sorted(rows, key=lambda r: (r["sweep"], r[SWEEPS[r["sweep"]][0]], r.get("seed", 0))))
    print("wrote", path)


if __name__ == "__main__":
    main()
