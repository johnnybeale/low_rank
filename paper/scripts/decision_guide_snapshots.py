"""Snapshot strategy for the decision guide: the same 3-day budget as decision_guide.py, but the light half put into
5 delays at the population maxima of I1..I5 (4.1 ns, 256 ns, 25.5 us, 1.41 ms, 0.1 s; purity 0.93, 0.95, 0.95, 0.77,
1.00), i.e. lifetimes assumed known, each delay read as one state.  Noise as decision_guide.py (k = 3.8 sqrt(16k/n)).
Per run: CC of each delay's qFo-Fo map (cofactor mask, d/3 grid) with the true qFo-Fo map of its state, the same CC
for the error-free snapshot (purity limit), and R_iso light-dark / matched baseline at each delay.
Compare with the state maps recovered by CKD from the 30-delay series (cc in the decision_guide npz).
Usage: python3 paper/scripts/decision_guide_snapshots.py D B SEED [SINGLE]
       -> paper/planning/drafts/decision_guide/snapshots[_single]/d<D>_b<B>_<seed>.csv
       SINGLE = 1-5: the whole light budget at the peak of that one intermediate instead of 5 snapshots
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decision_guide as dg  # noqa: E402
import si_runs  # noqa: E402,F401
import analyse as an  # noqa: E402
import sweep  # noqa: E402

T_PEAK = [4.09e-9, 2.56e-7, 2.55e-5, 1.41e-3, 1.0e-1]
d, b, seed = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
single = len(sys.argv) > 4                     # SINGLE: the whole light budget at one peak (state index 1-5)
STATES = [int(sys.argv[4]) - 1] if single else list(range(5))
T_RUN = [T_PEAK[j] for j in STATES]
out = os.path.join(si_runs.ROOT, dg.OUT, "snapshots_single" if single else "snapshots")
os.makedirs(out, exist_ok=True)
path = os.path.join(out, f"d{int(round(d * 10))}_b{int(round(b * 100)):02d}_{seed}.csv")
if os.path.exists(path):
    sys.exit()
kl, kd = dg.k_of(dg.TOTAL / 2 / len(T_RUN)), dg.k_of(dg.TOTAL / 2)
D = sweep.simulate_data(dict(n_delays=len(T_RUN), t=T_RUN, f=b, dmin=d, noise="donor", noise_scale=kl, noise_scale_dark=kd), seed)
hkl, Fs, cell, sg, Fd = (D[k] for k in ("hkl", "Fs", "cell", "sg", "Fd"))
sdF = np.sqrt(D["sigF_d"] ** 2 + np.mean(D["sigF_t"] ** 2, 0))
dF = D["Ft_obs"] - D["Fd_obs"]
an.SPACING = d / 3
size = [int(np.ceil(p / an.SPACING / 2) * 2) for p in (cell.a, cell.b, cell.c)]
m = an.make_masks(size, cell)["cofactor"]
ph = np.exp(1j * np.angle(Fd))
ms = np.mean(dF ** 2, 0)
w = 1 / (1 + sdF ** 2 / np.mean(sdF ** 2) + 0.05 * ms / np.mean(ms))
tomap = lambda x: an.to_map(hkl, w * x * ph, cell, sg, size)[m]
A_true = [tomap(np.abs(F) - np.abs(Fs[0])) for F in Fs[1:]]
X = [tomap(x) for x in dF]
X0 = [tomap(np.abs(F) - np.abs(Fd)) for F in D["Ft"]]          # error-free snapshot
cc = lambda a, c: float(np.corrcoef(a, c)[0, 1])
ri = lambda x, y: np.abs(x - y * x.sum() / y.sum()).sum() / x.sum()
A = sweep.simulate_data(dict(n_delays=2, f=b, dmin=d, noise="donor", noise_scale=kd), seed)["Fd_obs"]
B = sweep.simulate_data(dict(n_delays=2, f=b, dmin=d, noise="donor", noise_scale=kl), seed + 3000)["Fd_obs"]
base = ri(B, A)
with open(path, "w") as fh:
    fh.write("d,b,seed,state,t,cc_snapshot,cc_errorfree,ratio\n")
    for i, j in enumerate(STATES):
        fh.write(f"{d},{b},{seed},I{j + 1},{T_PEAK[j]:.3g},{cc(X[i], A_true[j]):.4f},{cc(X0[i], A_true[j]):.4f},"
                 f"{ri(D['Ft_obs'][i], D['Fd_obs']) / base:.4f}\n")
