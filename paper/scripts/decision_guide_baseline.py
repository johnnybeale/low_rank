"""Noise-only R_iso baseline for the decision-guide runs: a dark of one delay's quality (k_light) against the pooled
dark (k_dark), independent draws from the same donor (seed + 3000), so that light-dark / baseline = 1 without a signal. Added to each npz as riso_base.
Usage: python3 paper/scripts/decision_guide_baseline.py D   (one resolution, all b, N, seeds)"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decision_guide as dg  # noqa: E402
import si_runs  # noqa: E402,F401
import numpy as np  # noqa: E402
import sweep  # noqa: E402

ri = lambda x, y: np.abs(x - y * x.sum() / y.sum()).sum() / x.sum()
d = float(sys.argv[1])
for f in sorted(glob.glob(f"{dg.OUT}/d{int(round(d * 10))}_b*_n*/*.npz")):
    z = dict(np.load(f, allow_pickle=True))
    s, b = int(f.rsplit("_", 1)[1][:-4]), float(z["b"])
    A = sweep.simulate_data(dict(n_delays=2, f=b, dmin=d, noise="donor", noise_scale=float(z["k_dark"])), s)["Fd_obs"]
    B = sweep.simulate_data(dict(n_delays=2, f=b, dmin=d, noise="donor", noise_scale=float(z["k_light"])), s + 3000)["Fd_obs"]
    z["riso_base"] = ri(B, A)
    np.savez(f, **z)
print(d, "done")
