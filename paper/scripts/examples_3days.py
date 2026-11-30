"""3-day beamtime examples with a systematic-error floor.

Budget: 72 h at 36k indexed patterns/h = 2.59 M patterns, half dark (pooled) and half light, the light split over
N = 10, 20 or 30 delays.  Every dataset gets a systematic error of 1.77 % in |F| (sys_err; dark-dark R_iso floor ~2 %)
and a counting-noise level k chosen so that the simulated dark-dark R_iso equals the calibration
R_iso = 2 % + 11.6 / sqrt(n)  (lysozyme P4(3)2(1)2, 8.2/sqrt(n), x sqrt(2) for P2(1)2(1)2(1)).
k(R) is interpolated from simulated dark-dark R_iso at k = 0.05-2 (with sys_err), per resolution.
Samples: 1.5 A b = 5 %, 2.0 A b = 10 %, 3.0 A b = 20 %; qFo-Fo, seeds 0-9, K and P saved.
Usage: python3 paper/scripts/examples_3days.py CASE N SEED   -> paper/planning/drafts/examples_3days/<case>_n<N>/
       python3 paper/scripts/examples_3days.py --k               print the k values
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SYS = 0.0177
TOTAL = 72 * 36e3
CASES = {"d15_b05": (1.5, 0.05), "d20_b10": (2.0, 0.10), "d30_b20": (3.0, 0.20)}
KS = [0.05, 0.25, 0.5, 1, 2]
RDD = {1.5: [0.0217, 0.0311, 0.0424, 0.0622, 0.0949],      # simulated dark-dark R_iso with sys_err, k = KS
       2.0: [0.0218, 0.0314, 0.0430, 0.0631, 0.0944],
       3.0: [0.0223, 0.0342, 0.0483, 0.0727, 0.1127]}


def riso_target(n):
    return 0.02 + 8.2 * 2 ** 0.5 / np.sqrt(n)


def k_for(d, n):
    return float(np.exp(np.interp(np.log(riso_target(n)), np.log(RDD[d]), np.log(KS))))


if __name__ == "__main__":
    if sys.argv[1] == "--k":
        for c, (d, f) in CASES.items():
            print(c, "dark k %.3f (R %.3f)" % (k_for(d, TOTAL / 2), riso_target(TOTAL / 2)),
                  " ".join("n%d: %.0fk/delay k %.3f (R %.3f)" % (n, TOTAL / 2 / n / 1e3, k_for(d, TOTAL / 2 / n), riso_target(TOTAL / 2 / n)) for n in (10, 20, 30)))
        sys.exit()
    import si_runs  # noqa: E402
    import sweep  # noqa: E402
    case, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    d, f = CASES[case]
    over = dict(n_delays=n, f=f, noise_scale=k_for(d, TOTAL / 2 / n), noise_scale_dark=k_for(d, TOTAL / 2), sys_err=SYS)
    _orig = sweep.simulate_data
    sweep.simulate_data = lambda p, s: _orig({**p, **over}, s)
    si_runs.run_task(os.path.join(si_runs.ROOT, "paper/planning/drafts/examples_3days", f"{case}_n{n}"), d, seed, ["qfofo"])
