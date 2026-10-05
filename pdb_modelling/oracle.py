"""How much of the map error comes from the Fo-Fo representation itself?
With the TRUE populations, the best difference maps a representation allows are
X P^+ ; compare them with the true f (rho_i - rho_dark)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import analyse as an, lowrank as lr, populations as pop

z, cell, sg = an.load()
hkl, Fs, Ft, P = z["hkl"], z["F_state"], z["F_t"], z["P"]
size = [int(np.ceil(p / an.SPACING / 2) * 2) for p in (cell.a, cell.b, cell.c)]
m = an.make_masks(size, cell)["cofactor"]
Fd = Fs[0]; ph = np.exp(1j * np.angle(Fd))
rho = np.array([an.to_map(hkl, F, cell, sg, size)[m] for F in Fs])
A_true = pop.F_ACT * (rho[1:] - rho[0]).T
Pexc = P[1:] / pop.F_ACT
reps = {"Fo-Fo maps (observed)": np.abs(Ft) - np.abs(Fd),
        "first-order: Re[(F-Fd) e^-iphi]": np.real((Ft - Fd) * np.conj(ph)),
        "true complex differences": None}
for name, d in reps.items():
    if d is None:
        X = np.array([an.to_map(hkl, F - Fd, cell, sg, size)[m] for F in Ft]).T
    else:
        X = np.array([an.to_map(hkl, x * ph, cell, sg, size)[m] for x in d]).T
    A = X @ np.linalg.pinv(Pexc)
    s = lr.score(dict(A=A_true, P=Pexc), A, Pexc)
    scale = [float(np.sum(A[:, i] * A_true[:, i]) / np.sum(A_true[:, i] ** 2)) for i in range(5)]
    print(f"{name:34s} best-case diff-map error {s['err_A']:.3f}   amplitude ratio (fit/true) {np.round(scale, 2)}")
# per-state size of the true change
print("true change per state, rms(f*(rho_i-rho_d)) / rms(f*rho_d):", np.round(np.sqrt((A_true**2).mean(0)) / np.sqrt(((pop.F_ACT*rho[0])**2).mean()), 4))
