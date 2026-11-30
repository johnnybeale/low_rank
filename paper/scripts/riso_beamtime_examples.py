"""Measured R_iso for the beamtime examples (examples_beamtime.py): re-simulates the data only (no analysis).
For each sample and split: dark-dark R_iso of two datasets of one delay's quality, measured light-dark R_iso at the
delay of largest change (dark of the same quality), their ratio, and patterns per delay from the lysozyme calibration
(R_iso ~ 2 % + 8.2/sqrt(n), P4(3)2(1)2; x sqrt(2) for P2(1)2(1)2(1): n = (11.6 / R_dark-dark)^2, counting part only).
Usage: python3 paper/scripts/riso_beamtime_examples.py CASE -> paper/planning/drafts/examples_beamtime/riso_<case>.csv
"""
import os
import sys

os.environ.setdefault("F_ACT", "0.3"); os.environ.setdefault("DARK_START", "1"); os.environ.setdefault("STATE_SET", "states_clean")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "pdb_modelling"), ROOT]
os.chdir(ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sweep  # noqa: E402

CASES = {"d20_b20": (2.0, 0.20, 16.0), "d15_b10": (1.5, 0.10, 60.0), "d30_b30": (3.0, 0.30, 11.0)}
C_P212121 = 8.2 * 2 ** 0.5
ri = lambda a, b: np.sum(np.abs(a - b), -1) / np.sum(b, -1)
case = sys.argv[1]
d, f, B = CASES[case]
rows = []
for n in [10, 20, 30]:
    k = (2 * n / B) ** 0.5
    for s in range(10):
        D = sweep.simulate_data(dict(n_delays=n, f=f, dmin=d, noise="donor", noise_scale=k, noise_scale_dark=k), s)
        dd = float(ri(D["Fd_obs2"], D["Fd_obs"]))
        ld = float(ri(D["Ft_obs"], D["Fd_obs"]).max())
        rows.append(dict(case=case, delays=n, seed=s, k_light=k, riso_dark_dark=dd, riso_light_dark=ld,
                         ratio=ld / dd, patterns_per_delay=(C_P212121 / dd) ** 2))
pd.DataFrame(rows).to_csv(f"paper/planning/drafts/examples_beamtime/riso_{case}.csv", index=False, float_format="%.4g")
