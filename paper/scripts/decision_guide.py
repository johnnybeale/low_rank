"""Decision-guide runs: 3 days of beamtime with the noise calibrated to the real CarH data.

Calibration (CarH 200 nJ, 10 ns; P2(1)2(1)2(1), 2.5 A; French-Wilson amplitudes, R_iso after linear scaling):
  real half-set vs half-set (~16k crystals each)   15.1 / 12.6 /  9.5 %  to 2.5 / 3.0 / 4.0 A
  simulated dark-dark at 2.5 A, k = 4                15.4 / 12.9 / 10.4 %
  real on vs off (~32k each)                         12.8 /  9.8 /  7.1 %
  simulated light-dark 10 ns, k = 2.75, b = 25 %     13.4 / 10.3 /  8.1 %
so every sigma of the donor error model is scaled by k(n) = K_HALF * sqrt(N_HALF / n) for a dataset of n indexed
patterns, at every resolution; no systematic floor (interleaved dark: the half-sets show none).
Budget: 72 h at 36k indexed patterns/h = 2.59 M, half dark (pooled, one dataset) and half light, split over N delays.
qFo-Fo; one run = one (d, b, N, seed). Each npz also keeps R_iso dark-dark (two darks of one delay's quality)
and light-dark (largest over delays, dark of the pooled quality), both to dmin.

Usage: python3 paper/scripts/decision_guide.py D B N SEED     -> paper/planning/drafts/decision_guide/d<D>_b<B>_n<N>/
       python3 paper/scripts/decision_guide.py --list           all tasks, one per line (for xargs)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

K_HALF, N_HALF = 3.8, 16e3
TOTAL = 72 * 36e3
RES = [1.5, 2.0, 2.5, 3.0]
OCC = [0.05, 0.10, 0.20, 0.30]
NS = [10, 20, 30]
SEEDS = range(10)
OUT = "paper/planning/drafts/decision_guide"


def k_of(n):
    return K_HALF * np.sqrt(N_HALF / n)


def tag(d, b, n):
    return f"d{int(round(d * 10))}_b{int(round(b * 100)):02d}_n{n}"


if __name__ == "__main__":
    if sys.argv[1] == "--list":
        for d in sorted(RES):                       # 1.5 A first (slowest)
            for b in OCC:
                for n in NS:
                    for s in SEEDS:
                        print(d, b, n, s)
        sys.exit()
    import si_runs  # noqa: E402  (environment and paths)
    import sweep  # noqa: E402
    d, b, n, seed = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    out = os.path.join(si_runs.ROOT, OUT, tag(d, b, n))
    path = os.path.join(out, f"qfofo_{d:.1f}_{seed}.npz")
    if os.path.exists(path):
        sys.exit()
    kl, kd = k_of(TOTAL / 2 / n), k_of(TOTAL / 2)
    over = dict(n_delays=n, f=b, noise_scale=kl, noise_scale_dark=kd)
    _orig = sweep.simulate_data
    seen = {}

    def sim(p, s):
        D = _orig({**p, **over}, s)
        seen.update(D)
        return D

    sweep.simulate_data = sim
    si_runs.run_task(out, d, seed, ["qfofo"])
    ri = lambda x, y: np.abs(x - y * x.sum() / y.sum()).sum() / x.sum()
    ld = max(ri(seen["Fd_obs"], F) for F in seen["Ft_obs"])
    D2 = _orig(dict(n_delays=2, f=b, dmin=d, noise="donor", noise_scale=kl), seed)    # two darks at one delay's k
    z = dict(np.load(path, allow_pickle=True))
    z.update(riso_ld=ld, riso_dd=ri(D2["Fd_obs"], D2["Fd_obs2"]), k_light=kl, k_dark=kd, b=b, n_delays=n)
    np.savez(path, **z)
