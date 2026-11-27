"""Rerun two failing 3.0 A grid points with the full output (K, P), for the example panels of Fig. 2ab:
6 delays (b = 30 %) and b = 5 % (28 delays) at 3.0 A, and 8 delays at 2.5 A; qFo-Fo, donor errors, seeds 0-9.
Uses si_runs.run_task with the simulation parameters overridden.  -> paper/planning/drafts/examples_3A/<case>/
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import si_runs  # noqa: E402  (sets the environment and paths)
import sweep  # noqa: E402

CASES = {"n6": (3.0, dict(n_delays=6)), "b5": (3.0, dict(f=0.05)), "n8_25": (2.5, dict(n_delays=8))}
case, seed = sys.argv[1], int(sys.argv[2])
_orig = sweep.simulate_data
d, over = CASES[case]
sweep.simulate_data = lambda p, s: _orig({**p, **over}, s)
si_runs.run_task(os.path.join(si_runs.ROOT, "paper/planning/drafts/examples_3A", case), d, seed, ["qfofo"])
