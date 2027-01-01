"""Summary of the decision-guide runs (decision_guide.py).
Per (d, b, N): median and range of the lifetime error (geometric RMS over the five steps, from K; capped at 1e4 %),
median % of molecules in the wrong state (expm(K t) vs truth, 300 log-spaced delays), fraction of replicates with
lifetime error < 10 % and < 25 %, median R_iso dark-dark (two darks of one delay's
quality), light-dark (largest over delays, pooled dark), the matched baseline (one delay's dark vs the pooled dark) and
ratio = light-dark / baseline (median, min, max and quartiles over
replicates); lifetime error quartiles err_q25, err_q75.
-> paper/planning/drafts/decision_guide/summary.csv
"""
from __future__ import annotations

import glob
import os
import sys
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decision_guide as dg  # noqa: E402
from matched_populations import FloatArray, matched_populations  # noqa: E402

tf = np.logspace(-10, -1, 300)


def score(z: Mapping[str, FloatArray]) -> tuple[float, float]:
    """Return pooled lifetime and mean population errors in per cent for one saved fit."""
    K, kt = z["K"], 1 / z["tau_true"]
    Kt = np.zeros((6, 6))
    for j in range(5):
        Kt[j + 1, j], Kt[j, j] = kt[j], -kt[j]
    k = np.array([K[j + 1, j] for j in range(5)])
    lg = np.log(np.where(k > 0, kt / np.where(k > 0, k, 1), np.inf))
    e = min(100 * (np.exp(np.sqrt(np.mean(lg ** 2))) - 1), 1e4)
    P = matched_populations(z, tf)
    Pt = np.array([expm(Kt * x)[:, 0] for x in tf]).T
    return float(e), float(100 * np.mean(0.5 * np.abs(P - Pt).sum(0)))


rows = []
for d in dg.RES:
    for b in dg.OCC:
        for n in dg.NS:
            fs = glob.glob(f"{dg.OUT}/{dg.tag(d, b, n)}/*.npz")
            zs = [np.load(f, allow_pickle=True) for f in fs]
            zs = [z for z in zs if not bool(z["failed"]) and "riso_dd" in z.files]
            if not zs:
                continue
            sc = np.array([score(z) for z in zs])
            dd = np.array([float(z["riso_dd"]) for z in zs])
            bs = np.array([float(z["riso_base"]) for z in zs])
            ld = np.array([float(z["riso_ld"]) for z in zs])
            rows.append(dict(d=d, b=b, delays=n, reps=len(zs), patterns_per_delay=dg.TOTAL / 2 / n,
                             k_light=float(zs[0]["k_light"]), riso_dd=np.median(dd), riso_ld=np.median(ld), riso_base=np.median(bs),
                             ratio=np.median(ld / bs), ratio_min=np.min(ld / bs), ratio_max=np.max(ld / bs),
                             ratio_q25=np.percentile(ld / bs, 25), ratio_q75=np.percentile(ld / bs, 75),
                             err_q25=np.percentile(sc[:, 0], 25), err_q75=np.percentile(sc[:, 0], 75), median_err=np.median(sc[:, 0]), min_err=sc[:, 0].min(),
                             max_err=sc[:, 0].max(), frac_lt10=np.mean(sc[:, 0] < 10), frac_lt25=np.mean(sc[:, 0] < 25),
                             median_wrong_state=np.median(sc[:, 1])))
s = pd.DataFrame(rows)
s.to_csv(f"{dg.OUT}/summary.csv", index=False, float_format="%.4g")
pd.set_option("display.width", 200)
print(s.drop(columns=["patterns_per_delay", "k_light"]).round(3).to_string(index=False))
