"""Reanalysis behind the paper's numbers. No new simulations: reads stored results.

Run from the repository root:  .venv/bin/python paper/scripts/reanalysis.py
Writes paper/numbers.json and prints the same numbers.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import beta

sys.path.insert(0, ".")
import datasets as ds  # noqa: E402
import lowrank as lr  # noqa: E402

STEPS = ["dark→I1", "I1→I2", "I2→I3", "I3→I4", "I4→I5"]
out = {}


def clopper_pearson(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def load_runs():
    rows = []
    for p in sorted(glob.glob("ra_resolution_grid/results/*/task_*.json")):
        r = json.load(open(p))
        rows.append(r)
    d = pd.DataFrame(rows)
    ok = d.status == "ok"
    d["life_err_pct"] = d["life_err_pct"].where(ok, np.inf)
    for i in range(5):
        d[f"err{i}"] = [
            # same symmetric definition as life_err_pct in pdb_modelling/sweep.py
            100 * (10 ** abs(np.log10(r["life_found"][i] / r["life_true"][i])) - 1)
            if r.get("status") == "ok" else np.inf
            for r in rows]
    return d


def logistic(X, y):
    """Maximum-likelihood logistic fit with Wald 95% intervals (intercept first)."""
    X = np.column_stack([np.ones(len(y)), X])

    def nll(b):
        z = X @ b
        return np.sum(np.logaddexp(0, z) - y * z)
    b = minimize(nll, np.zeros(X.shape[1]), method="BFGS").x
    p = 1 / (1 + np.exp(-X @ b))
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    se = np.sqrt(np.diag(cov))
    return [dict(est=float(e), lo=float(e - 1.96 * s), hi=float(e + 1.96 * s)) for e, s in zip(b, se)]


d = load_runs()
deld = d[d.grid == "res_x_delays"].copy()
actd = d[d.grid == "res_x_activation"].copy()

# ---- run accounting
a = deld[deld.n_delays == 28].sort_values(["dmin", "seed"])
b = actd[np.isclose(actd.f, 0.3)].sort_values(["dmin", "seed"])
dup = bool(np.allclose(a.life_err_pct.values, b.life_err_pct.values))
out["runs"] = dict(total=len(d), failed=int((d.status != "ok").sum()),
                   shared_between_grids=len(a) if dup else 0,
                   unique=len(d) - (len(a) if dup else 0))
out["failed_points"] = d[d.status != "ok"][["dmin", "n_delays", "f", "seed"]].to_dict("records")

# ---- reliability with exact intervals, at several thresholds
def table(g, key):
    res = []
    for (dm, x), s in g.groupby(["dmin", key]):
        row = dict(dmin=float(dm), x=float(x), n=len(s))
        for th in (10, 20, 30, 50):
            k = int((s.life_err_pct < th).sum())
            row[f"k{th}"] = k
        row["ci10"] = clopper_pearson(row["k10"], len(s))
        row["rank_median"] = float(s.rank_gd.median())
        row["rank_min"], row["rank_max"] = float(s.rank_gd.min()), float(s.rank_gd.max())
        res.append(row)
    return res


out["delays"] = table(deld, "n_delays")
out["activation"] = table(actd, "f")

# ---- which lifetime limits reliability
mask = (d.n_delays >= 12) & (d.f >= 0.2) & (d.status == "ok")
m = d[mask]
out["worst_step_counts"] = {k: int(v) for k, v in m.life_worst_step.value_counts().items()}
out["worst_step_total"] = int(mask.sum())
base = deld[(deld.n_delays == 28)]
out["per_step_within10_baseline"] = {
    str(dm): {STEPS[i]: float((s[f"err{i}"] < 10).mean()) for i in range(5)} for dm, s in base.groupby("dmin")}
others = (m[[f"err{i}" for i in (0, 1, 2, 4)]] < 10).all(axis=1).mean()
out["all_but_I3I4_within10"] = float(others)
out["all_within10"] = float((m.life_err_pct < 10).mean())

# ---- trends: logistic regressions, excluding the 6- and 7-delay rows (no information)
g = deld[deld.n_delays >= 8]
out["logit_delays"] = dict(zip(["intercept", "ln_delays", "dmin"], logistic(
    np.column_stack([np.log(g.n_delays), g.dmin]), (g.life_err_pct < 10).astype(float).values)))
g = actd[(actd.f >= 0.2) & (actd.f <= 0.7)]
out["logit_activation"] = dict(zip(["intercept", "ln_f", "dmin"], logistic(
    np.column_stack([np.log(g.f), g.dmin]), (g.life_err_pct < 10).astype(float).values)))

# ---- rank
okd = d[d.status == "ok"]
rel = okd[okd.life_err_pct < 10]
out["rank_at_reliable"] = {int(k): int(v) for k, v in rel.rank_gd.value_counts().sort_index().items()}
out["n_reliable"] = len(rel)

# ---- maps against the oracle
ok2 = okd[(okd.n_delays >= 12) & (okd.f >= 0.2)]
diff = ok2.dmap_cc - ok2.oracle_cc
out["dmap_minus_oracle_good"] = dict(median=float(diff.median()), min=float(diff.min()), max=float(diff.max()))
pts = okd.groupby(["grid", "dmin", "n_delays", "f"], dropna=False)[["dmap_cc", "oracle_cc"]].median()
exc = pts.dmap_cc - pts.oracle_cc
out["dmap_minus_oracle_all_points"] = dict(min=float(exc.min()), max=float(exc.max()))
pts = okd[okd.grid == "res_x_activation"].groupby(["dmin", "f"])[["ext_cc", "dark_cc", "dmap_cc", "oracle_cc"]].median()
out["ext_minus_dark_activation"] = {f"{k[0]}_{k[1]}": float(v) for k, v in (pts.ext_cc - pts.dark_cc).items()}
pts = okd[okd.grid == "res_x_delays"].groupby(["dmin", "n_delays"])[["ext_cc", "dark_cc"]].median()
out["ext_minus_dark_delays"] = {f"{k[0]}_{k[1]}": float(v) for k, v in (pts.ext_cc - pts.dark_cc).items()}

# ---- other diagnostics
out["alpha_over_f_reliable"] = dict(zip(("min", "median", "max"), map(float, (
    rel.alpha_over_f.min(), rel.alpha_over_f.median(), rel.alpha_over_f.max()))))
out["spread_zero_fraction"] = float((okd.spread == 0).mean())
out["spread_zero_fraction_reliable"] = float((rel.spread == 0).mean())
lof = okd.lof.dropna()
out["lof"] = dict(n=len(lof), max=float(lof.max()), above_1p02=int((lof > 1.02).sum()),
                  nan_runs=int(okd.lof.isna().sum()),
                  nan_delays=sorted(map(int, okd[okd.lof.isna()].n_delays.unique())))
out["snr_by_f"] = {str(k): float(v) for k, v in okd[okd.grid == "res_x_activation"].groupby("f").snr_dF.median().items()}
out["reflections_by_dmin"] = {str(k): int(v) for k, v in okd.groupby("dmin").n_reflections.median().items()}
out["B_by_dmin"] = {str(k): float(v) for k, v in okd.groupby("dmin").B_mean.median().items()}

# ---- the eigenvector-identification shortcut, error measured like every other method
sc = {}
for name, f in ds.BASELINE.items():
    X, tr = f(noise=0.01)
    r = lr.paper_svd_recipe(X, tr["t"], tr["K"].shape[0], "parallel" if "parallel" in name else "linear")
    sc[name] = {k: float(v) for k, v in lr.score(tr, r["A"], r["P"]).items()}
    sc[name]["data_residual"] = float(lr.rel_resid(X, r["A"] @ r["P"]))
out["shortcut"] = sc

# ---- spectroscopic benchmark, spread against actual error
b = pd.DataFrame(json.load(open("results/resolve_bench.json")))
t = b.groupby("case", sort=False)[["Constrained kinetic", "Target fit", "NMF", "spread", "coverage", "lof"]].mean()
out["benchmark"] = {k: {c: float(v[c]) for c in t.columns} for k, v in t.iterrows()}

# ---- toy crystal
c = json.load(open("results/crystal.json"))
act = [r for r in c if r["which"] == "X_map" and r["noise"] == 0.01 and r["move"] == 1.0]
out["cc_dark_toy"] = np.mean([r["cc_dark"] for r in act], axis=0).tolist()

# ---- TtCarH error-free
a = json.load(open("pdb_modelling/f1.00_clean_darkstart/analysis_cofactor.json"))["cofactor"]
out["ttcarh_clean"] = {k: a[k] for k in ("lifetimes_true", "lifetimes_found", "alpha_over_f", "err_A",
                                         "err_A_target_fit", "cos_P", "spread", "lof", "cc_ext", "cc_dark")}

json.dump(out, open("paper/numbers.json", "w"), indent=1, ensure_ascii=False)
for k in out:
    if k not in ("delays", "activation", "ext_minus_dark_activation", "ext_minus_dark_delays"):
        print(k, out[k])
print("delays: k10/10 by (dmin, N)")
print(pd.DataFrame(out["delays"]).pivot(index="x", columns="dmin", values="k10"))
print("delays k20"); print(pd.DataFrame(out["delays"]).pivot(index="x", columns="dmin", values="k20"))
print("activation k10"); print(pd.DataFrame(out["activation"]).pivot(index="x", columns="dmin", values="k10"))
print("activation k20"); print(pd.DataFrame(out["activation"]).pivot(index="x", columns="dmin", values="k20"))
