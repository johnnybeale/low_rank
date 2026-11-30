"""Example samples under a fixed beamtime split over 10, 20 or 30 delays (qFo-Fo, donor errors, seeds 0-9), with K
and P saved.  Beamtime B per sample is chosen so the per-delay signal-to-noise ratio is ~0.70 / 0.50 / 0.40 for
10 / 20 / 30 delays: dark and light interleaved 1:1, k_light = sqrt(2 n / B), k_dark = sqrt(2 / B).
Usage: python3 paper/scripts/examples_beamtime.py CASE N SEED  -> paper/planning/drafts/examples_beamtime/<case>_n<N>/
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import si_runs  # noqa: E402  (sets the environment and paths)
import sweep  # noqa: E402

CASES = {"d20_b20": (2.0, 0.20, 16.0), "d15_b10": (1.5, 0.10, 60.0), "d30_b30": (3.0, 0.30, 11.0)}   # d, f, B
case, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
d, f, B = CASES[case]
over = dict(n_delays=n, f=f, noise_scale=(2 * n / B) ** 0.5, noise_scale_dark=(2 / B) ** 0.5)
_orig = sweep.simulate_data
sweep.simulate_data = lambda p, s: _orig({**p, **over}, s)
si_runs.run_task(os.path.join(si_runs.ROOT, "paper/planning/drafts/examples_beamtime", f"{case}_n{n}"), d, seed, ["qfofo"])
