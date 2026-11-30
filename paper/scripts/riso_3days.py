"""Measured R_iso for the 3-day examples (examples_3days.py), data only: dark-dark of two datasets of one delay's
quality, light-dark at the delay of largest change (dark of the same quality), both with the systematic error.
Usage: python3 paper/scripts/riso_3days.py CASE -> paper/planning/drafts/examples_3days/riso_<case>.csv"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import examples_3days as ex  # noqa: E402
import si_runs  # noqa: E402,F401  (environment and paths)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sweep  # noqa: E402

ri = lambda a, b: np.sum(np.abs(a - b), -1) / np.sum(b, -1)
case = sys.argv[1]
d, f = ex.CASES[case]
rows = []
for n in (10, 20, 30):
    k = ex.k_for(d, ex.TOTAL / 2 / n)
    for s in range(10):
        D = sweep.simulate_data(dict(n_delays=n, f=f, dmin=d, noise="donor", noise_scale=k, noise_scale_dark=k, sys_err=ex.SYS), s)
        dd, ld = float(ri(D["Fd_obs2"], D["Fd_obs"])), float(ri(D["Ft_obs"], D["Fd_obs"]).max())
        rows.append(dict(case=case, delays=n, seed=s, patterns_per_delay=ex.TOTAL / 2 / n, riso_dark_dark=dd,
                         riso_light_dark=ld, ratio=ld / dd))
pd.DataFrame(rows).to_csv(f"paper/planning/drafts/examples_3days/riso_{case}.csv", index=False, float_format="%.4g")
