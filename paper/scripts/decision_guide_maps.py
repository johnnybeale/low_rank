"""Map quality, snapshots vs kinetic series (decision_guide_snapshots.py, decision_guide.py).
Per (d, b): median over states I1..I5 and replicates of the CC with the true state map, for the 5 snapshots
(and their error-free purity limit) and for the CKD-recovered state maps of the 10-, 20- and 30-delay series; and for I2 alone: the series (30 delays), its
snapshot among 5, and a single snapshot with the whole light budget (I2_single, with its R_iso ratio).
-> paper/planning/drafts/decision_guide/maps_summary.csv"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decision_guide as dg  # noqa: E402

S = pd.concat(pd.read_csv(f) for f in glob.glob(f"{dg.OUT}/snapshots/*.csv"))
S.to_csv(f"{dg.OUT}/snapshots_all.csv", index=False)
S1 = pd.concat(pd.read_csv(f) for f in glob.glob(f"{dg.OUT}/snapshots_single/*.csv"))      # whole budget at the I2 peak
S1.to_csv(f"{dg.OUT}/snapshots_single_all.csv", index=False)
rows = []
for (d, b), g in S.groupby(["d", "b"]):
    r = dict(d=d, b=b, cc_snapshot=g.cc_snapshot.median(), cc_snapshot_errorfree=g.cc_errorfree.median(),
             snapshot_ratio=g.ratio.median())
    for n in dg.NS:
        cc = [np.asarray(np.load(f, allow_pickle=True)["cc"]) for f in glob.glob(f"{dg.OUT}/{dg.tag(d, b, n)}/*.npz")]
        r[f"cc_series_n{n}"] = float(np.median(np.concatenate(cc)))
        if n == 30:
            r["I2_series_n30"] = float(np.median([c[1] for c in cc]))
    r["I2_snapshot5"] = g[g.state == "I2"].cc_snapshot.median()
    g1 = S1[(S1.d == d) & (S1.b == b)]
    r["I2_single"], r["I2_single_ratio"] = g1.cc_snapshot.median(), g1.ratio.median()
    rows.append(r)
s = pd.DataFrame(rows)
s.to_csv(f"{dg.OUT}/maps_summary.csv", index=False, float_format="%.3f")
print(s.round(2).to_string(index=False))
