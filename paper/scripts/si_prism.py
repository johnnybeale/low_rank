"""GraphPad Prism tables for one SI figure (one input, one resolution), from the si_runs.py output.

Usage: python3 paper/scripts/si_prism.py INPUT D [RUNDIR]     (RUNDIR default: ra_si_runs/results)
-> paper/si/prism/si_<input>_<d>_<panel>.csv

  a_populations   XY: delay (s), smooth p(t) = expm(K t) p0 on 200 log-spaced delays;
                  columns dark_true..I5_true first, then <state>_rep1..10, grouped by state
  b_pop_error     XY: same delays, recovered - true population, <state>_rep1..10
  c_step_error    column table: % error of each step's lifetime (1/K[j+1,j], not sorted), rows = replicates;
                  blank = step not found (no positive rate constant)
  c_errorfree     the same for the error-free run (one row)
  delays          the 28 measured delays (for tick marks)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.linalg import expm

inp, d = sys.argv[1], float(sys.argv[2])
RUN = sys.argv[3] if len(sys.argv) > 3 else "ra_si_runs/results"
STATES = ["dark", "I1", "I2", "I3", "I4", "I5"]
STEPS = ["dark-I1", "I1-I2", "I2-I3", "I3-I4", "I4-I5"]
OUT = "paper/si/prism"
os.makedirs(OUT, exist_ok=True)


def load(f):
    z = np.load(f, allow_pickle=True)
    return None if bool(z["failed"]) else {k: z[k] for k in z.files}


files = sorted(glob.glob(f"{RUN}/{inp}_{d:.1f}_[0-9]*.npz"), key=lambda p: int(p.rsplit("_", 1)[1][:-4]))
runs = [load(f) for f in files]
if any(r is None for r in runs):
    sys.exit(f"{sum(r is None for r in runs)} failed runs; not handled")
ref_f = f"{RUN}/{inp}_{d:.1f}_-1.npz"
ref = load(ref_f) if os.path.exists(ref_f) else None
t = runs[0]["t"]
k_true = 1 / runs[0]["tau_true"]
K_true = np.zeros((6, 6))
for j in range(5):
    K_true[j + 1, j], K_true[j, j] = k_true[j], -k_true[j]

tf = np.logspace(np.log10(t[0]), np.log10(t[-1]), 200)
p0 = np.eye(6)[0]
curve = lambda K: np.array([expm(K * x) @ p0 for x in tf]).T          # (6, len(tf))
Pt = curve(K_true)
Pr = [curve(r["K"]) for r in runs]
reps = range(1, len(runs) + 1)

a = {"delay_s": tf}
b = {"delay_s": tf}
for j, s in enumerate(STATES):
    a[f"{s}_true"] = Pt[j]
for j, s in enumerate(STATES):
    for i, P in zip(reps, Pr):
        a[f"{s}_rep{i}"] = P[j]
        b[f"{s}_rep{i}"] = P[j] - Pt[j]

def step_err(r):
    k = np.array([r["K"][j + 1, j] for j in range(5)])
    return 100 * (k_true / np.where(k > 0, k, np.nan) - 1)

base = f"{OUT}/si_{inp}_{d:.1f}"
fmt = "%.6g"
pd.DataFrame(a).to_csv(f"{base}_a_populations.csv", index=False, float_format=fmt)
pd.DataFrame(b).to_csv(f"{base}_b_pop_error.csv", index=False, float_format=fmt)
E = pd.DataFrame([step_err(r) for r in runs], columns=STEPS, index=pd.Index(reps, name="replicate"))
E.to_csv(f"{base}_c_step_error.csv", float_format=fmt)
if ref is not None:
    pd.DataFrame([step_err(ref)], columns=STEPS).to_csv(f"{base}_c_errorfree.csv", index=False, float_format=fmt)
pd.DataFrame({"delay_s": t}).to_csv(f"{base}_delays.csv", index=False, float_format=fmt)

dmax = max(np.abs(P - Pt).max() for P in Pr)
print(f"{inp} {d} A: {len(runs)} replicates; max |recovered - true population| {dmax:.4f}; "
      f"step error range {np.nanmin(E.values):.1f} to {np.nanmax(E.values):.1f} %, not found {int(E.isna().sum().sum())}")
