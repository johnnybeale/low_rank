"""Full output of the TtCarH runs for the SI per-input figures.

Same simulation and analysis as pdb_modelling/inputs_check.py (b = 30 %, 28 delays,
donor errors, seed -1 = error-free reference), but keeps what the stored inputs_check
results do not: the recovered rate matrix K, initial vector p0 and populations P (states ordered
dark*, I1..I5 by matching the recovered signals to the truth), the lifetimes, the signal CC, LOF and
rank estimate.  One task = one (resolution, seed), all six inputs on the same simulated data.

Usage (from the repository root or anywhere):
  python paper/scripts/si_runs.py OUTDIR D SEED [INPUT ...]     one task
  python paper/scripts/si_runs.py OUTDIR --job N                 task N of DESIGN (SLURM array)
  python paper/scripts/si_runs.py OUTDIR --list                  print DESIGN
INPUT: fofo qfofo dF dF_sigma dI dI_sigma (default: all).  -> OUTDIR/<input>_<d>_<seed>.npz
The optional invsigma input uses 1/sigma amplitude weights before the Fourier transform.
Finished (input, d, seed) files are skipped, so a rerun only does what is missing.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from importlib import import_module
from typing import Final, TypeAlias

os.environ.setdefault("F_ACT", "0.3")
os.environ.setdefault("DARK_START", "1")
os.environ.setdefault("STATE_SET", "states_clean")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "pdb_modelling"))
sys.path.insert(0, ROOT)

import gemmi  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

INITIAL_POPULATIONS: Final = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
DEFAULT_OCCUPANCY: Final = 0.3
SAMPLING: Final = 3
RES = [1.0, 1.5, 2.0, 2.5, 3.0]
SEEDS = [-1] + list(range(10))
INPUTS = ["fofo", "qfofo", "dF", "dF_sigma", "dI", "dI_sigma"]
DESIGN = [(d, s) for d in RES for s in SEEDS]          # 55 tasks; expensive (1.0 A) first
GridSize: TypeAlias = tuple[int, ...]


@lru_cache(maxsize=1)
def _cofactor_indices(size: GridSize, cell_parameters: tuple[float, ...]) -> NDArray[np.intp]:
    an = import_module("analyse")
    cell = gemmi.UnitCell(*cell_parameters)
    mask = an.make_masks(list(size), cell)["cofactor"]
    # Keep the original boolean indexing order for the seeded constraint sampling.
    return np.asarray(np.ravel_multi_index(np.nonzero(mask), size, order="F"), dtype=np.intp)


def run_task(
    out: str, d: float, seed: int, inputs: list[str] = INPUTS, *,
    b_model: str | None = None, occupancy: float = DEFAULT_OCCUPANCY,
) -> None:
    """Fit all requested inputs to one series and save matched states and rate matrices.

    Parameters
    ----------
    out
        Directory specific to the selected model and occupancy.
    d, seed
        Resolution in Å and replicate index. Use -1 for noiseless data.
    inputs
        Input names to analyse using the same observed series.
    b_model
        Selecting a model explicitly applies it to the noiseless control as well.
    occupancy
        Fraction of triggered molecules.
    """
    sweep = import_module("sweep")
    pop = import_module("populations")
    rs = import_module("resolve")
    lr = import_module("lowrank")
    todo = [i for i in inputs if not os.path.exists(os.path.join(out, f"{i}_{d:.1f}_{seed}.npz"))]
    if not todo:
        print(f"{d} A seed {seed}: done", flush=True)
        return
    os.makedirs(out, exist_ok=True)
    noisy = seed >= 0
    D = sweep.simulate_data(
        dict(n_delays=28, f=occupancy, dmin=d, noise="donor" if noisy else False, b_model=b_model),
        max(seed, 0),
    )
    metadata = dict(donor=str(D["extra"].get("donor", "")), b_model=D["extra"].get("b_model", "native"),
                    b_parameter=D["extra"].get("b_parameter", np.nan), occupancy=occupancy,
                    seed=seed, resolution=d)
    hkl, Fs, cell, sg, t, Pkin, Fd = (D[k] for k in ("hkl", "Fs", "cell", "sg", "t", "Pkin", "Fd"))
    if noisy:
        Fd_o, Ft_o, Id_o, It_o = D["Fd_obs"], D["Ft_obs"], D["Id_obs"], D["It_obs"]
        sdI = np.sqrt(D["sigI_d"] ** 2 + np.mean(D["sigI_t"] ** 2, 0))
        sdF = np.sqrt(D["sigF_d"] ** 2 + np.mean(D["sigF_t"] ** 2, 0))
    else:
        Fd_o, Ft_o = np.abs(Fd), np.abs(D["Ft"])
        Id_o, It_o = Fd_o ** 2, Ft_o ** 2
        sdI = sdF = np.ones_like(Fd_o)
    tau_true = np.array(sorted([pop.TAU_FORM] + list(pop.LIFETIMES)))
    Fa = np.abs(Fs)
    Is = Fa ** 2
    dF = Ft_o - Fd_o
    if {"fofo", "qfofo", "invsigma"} & set(todo):
        size = tuple(int(np.ceil(p / (d / SAMPLING) / 2) * 2) for p in (cell.a, cell.b, cell.c))
        indices = _cofactor_indices(size, tuple(cell.parameters))
        miller = hkl.astype(np.int32)

        def masked_map(factors: NDArray[np.complex128]) -> NDArray[np.float32]:
            asu = gemmi.ComplexAsuData(cell, sg, miller, factors.astype(np.complex64))
            grid = asu.transform_f_phi_to_map(exact_size=list(size))
            return np.asarray(grid).ravel(order="F")[indices]

        ph = np.exp(1j * np.angle(Fd))
        rho = np.array([masked_map(F) for F in Fs])

    for inp in todo:
        path = os.path.join(out, f"{inp}_{d:.1f}_{seed}.npz")
        if inp in ("fofo", "qfofo", "invsigma"):
            if inp == "fofo":
                w = np.ones_like(dF[0])
                A_true = (rho[1:] - rho[0]).T
            else:
                if inp == "invsigma":
                    w = 1 / sdF
                    w = w / w.max()
                else:
                    ms = np.mean(dF ** 2, 0)
                    w = 1 / (1 + sdF ** 2 / np.mean(sdF ** 2) + 0.05 * ms / np.mean(ms))
                A_true = np.array([masked_map(w * (np.abs(F) - np.abs(Fs[0])) * ph)
                                   for F in Fs[1:]]).T
            X = np.array([masked_map(w * dd * ph) for dd in dF]).T
            g, floor = rho[0], 1.2 * rho[0].min()
        else:
            w = {"dF": 1, "dF_sigma": 1 / sdF, "dI": 1, "dI_sigma": 1 / sdI}[inp]
            if inp.startswith("dF"):
                X, g, A_true = (dF * w).T, Fd_o * w, ((Fa[1:] - Fa[0]) * w).T
            else:
                X, g, A_true = ((It_o - Id_o) * w).T, np.clip(Id_o, 0, None) * w, ((Is[1:] - Is[0]) * w).T
            floor = 0.0
        try:
            r = rs.resolve(
                X, t, n=len(INITIAL_POPULATIONS), p0=INITIAL_POPULATIONS, g=g, g_floor=floor,
                n_random=0, max_rows=8000, seed=max(seed, 0),
            )
        except Exception as e:  # noqa: BLE001
            np.savez(path, failed=True, error=repr(e), **metadata)
            print(f"{inp} {d} A seed {seed}: failed {e!r}", flush=True)
            continue
        perm, _, _ = lr.match(A_true.T, r["A"].T)
        rest = [j for j in range(6) if j not in list(perm)]
        order = rest + list(perm)                       # dark*, I1..I5
        P = r["P"][order]
        K = r["K"][np.ix_(order, order)]
        cc = [float(np.corrcoef(r["A"][:, perm[i]], A_true[:, i])[0, 1]) for i in range(5)]
        tau = np.sort(1 / r["rates"])
        np.savez(path, failed=False, t=t, P=P, Pkin=Pkin, K=K, p0=INITIAL_POPULATIONS[order],
                 tau=tau, tau_true=tau_true, cc=cc,
                 lof=r["lof"], rank=lr.estimate_rank(X), **metadata)
        worst = 100 * (10 ** np.max(np.abs(np.log10(tau / tau_true))) - 1)
        print(f"{inp} {d} A seed {seed}: worst {worst:.1f}%  pop {np.abs(P - Pkin).max():.3f}", flush=True)
        # The fitted space retains X and all candidate maps until the result is released.
        del r, X


def main() -> None:
    """Run a single condition or list the array index for each job."""
    a = sys.argv[1:]
    out = a[0]
    if a[1:2] == ["--list"]:
        for i, (d, s) in enumerate(DESIGN):
            print(i, d, s)
    elif a[1:2] == ["--job"]:
        d, s = DESIGN[int(a[2])]
        print(f"task {a[2]}: {d} A, seed {s}", flush=True)
        run_task(out, d, s)
    else:
        run_task(out, float(a[1]), int(a[2]), a[3:] or INPUTS)


if __name__ == "__main__":
    main()
