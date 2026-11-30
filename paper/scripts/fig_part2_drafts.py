"""Draft Part 2 figures (2a+2b, 2c data quality, 2d fixed beamtime) from the stored grid results, qFo-Fo maps.

Metrics (the grids stored only sorted lifetimes and the largest population error):
  lifetime error  e = exp(RMS_j ln(tau_j/tau_j,true)) - 1, sorted lifetimes, %, capped at 1000 %
  population error  largest |recovered - true population| over states and delays, %  (catches swaps)
Occupancy limited to <= 50 %.  Drafts -> paper/planning/drafts/, Prism CSVs -> paper/planning/drafts/csv/
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INP = "FoFo maps, q-weighted"
CAP = 1000.0
OUT = "paper/planning/drafts"
os.makedirs(f"{OUT}/csv", exist_ok=True)
RES = [1.0, 1.5, 2.0, 2.5, 3.0]
COL = dict(zip(RES, ["#0b3c7d", "#2a78d6", "#1baf7a", "#c98500", "#d55181"]))
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titlelocation": "left", "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})


def load(grid):
    rows = []
    for f in glob.glob(f"{grid}/results/*/*.json"):
        j = json.load(open(f))
        r = j["inputs"].get(INP, {})
        if r.get("status") == "ok":
            L = np.log1p(np.array(r["lifetime_err_pct"]) / 100)
            e = min(100 * (np.exp(np.sqrt(np.mean(L ** 2))) - 1), CAP)
            p = 100 * r["pop_err"]
        else:
            e, p = CAP, 100.0
        q = j["quality"]
        rows.append(dict(point=j["point"], d=j["d"], f=j["f"], n=j["n_delays"], k=j["noise_scale"],
                         b=j.get("budget"), seed=j["seed"], e=e, p=p,
                         ratio=q["riso_signal"] / q["riso_noise"] if q.get("riso_noise") else np.nan))
    return pd.DataFrame(rows)


Q = load("ra_quality_grid")
B = load("ra_beamtime")
Qn, Qef = Q[Q.seed >= 0], Q[Q.seed < 0]


def summ(df, by):
    g = df.groupby(by)
    return pd.DataFrame({m + s: g[m].quantile(qq) for m in "ep" for s, qq in [("_med", .5), ("_q1", .25), ("_q3", .75)]}).reset_index()


def line(ax, s, x, m, col, lab, off=1.0, **kw):
    ax.errorbar(s[x] * off, s[m + "_med"], yerr=[s[m + "_med"] - s[m + "_q1"], s[m + "_q3"] - s[m + "_med"]],
                fmt="o-", ms=3.5, lw=1.2, capsize=2, color=col, label=lab, **kw)


def prism(s, x, m, name, series="d"):
    """wide Prism table: X, then per series median, Q1, Q3 (Prism: 'Mean/median with error' columns)."""
    w = s.pivot(index=x, columns=series, values=[m + "_med", m + "_q1", m + "_q3"])
    w.columns = [f"{c[1]:g}_{c[0].split('_')[1]}" for c in w.columns]
    w = w[sorted(w.columns, key=lambda c: (float(c.split("_")[0]), ["med", "q1", "q3"].index(c.split("_")[1])))]
    w.to_csv(f"{OUT}/csv/{name}.csv", float_format="%.4g")


def deco(ax, xl, yl, logx=True):
    ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
    ax.axhline(10, ls=":", color="k", lw=0.8)
    ax.set(xlabel=xl, ylabel=yl)


# ---------- 2a + 2b: occupancy and delays, per resolution -------------------------------------------
occ = Qn[(Qn.n == 28) & (Qn.k == 1) & (Qn.f <= 0.5)]
dly = Qn[(Qn.f == 0.3) & (Qn.k == 1)]
so, sd = summ(occ, ["d", "f"]), summ(dly, ["d", "n"])
so["b_pct"] = 100 * so.f
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6), constrained_layout=True)
offs = dict(zip(RES, [0.94, 0.97, 1.0, 1.03, 1.06]))
for d in RES:
    for m, r in [("e", 0), ("p", 1)]:
        line(ax[r, 0], so[so.d == d], "b_pct", m, COL[d], f"{d:.1f} Å", offs[d])
        line(ax[r, 1], sd[sd.d == d], "n", m, COL[d], f"{d:.1f} Å", offs[d])
for r, yl in [(0, "lifetime error (%)"), (1, "largest population error (%)")]:
    deco(ax[r, 0], "occupancy b (%)", yl)
    deco(ax[r, 1], "number of delays", yl)
    ax[r, 0].set_xticks([5, 10, 15, 20, 30, 50], ["5", "10", "15", "20", "30", "50"])
    ax[r, 1].set_xticks([6, 8, 10, 14, 20, 28, 40], ["6", "8", "10", "14", "20", "28", "40"])
    ax[r, 0].minorticks_off(); ax[r, 1].minorticks_off()
ax[0, 0].set_title("(a) occupancy, 28 delays"); ax[0, 1].set_title("(b) number of delays, b = 30 %")
ax[1, 0].set_title("(c) occupancy, 28 delays"); ax[1, 1].set_title("(d) number of delays, b = 30 %")
ax[0, 1].legend(fontsize=7, title="resolution", title_fontsize=7)
fig.suptitle("2a/2b draft: qFo–Fo, donor errors, median and IQR of 10 replicates; dotted 10 %", x=0.01, ha="left")
fig.savefig(f"{OUT}/fig_part2ab_2x2.pdf"); fig.savefig(f"{OUT}/fig_part2ab_2x2.png", dpi=150)
for m, lab in [("e", "lifetime"), ("p", "population")]:
    prism(so, "b_pct", m, f"prism_part2a_occupancy_{lab}")
    prism(sd, "n", m, f"prism_part2b_delays_{lab}")

# replicate tables for Prism (X, then 10 replicate sub-columns per resolution; Prism computes median and IQR)
def prism_reps(df, x, m, name, xscale=1):
    df = df.assign(X=df[x] * xscale, rep=df.groupby(["d", x]).seed.rank(method="first").astype(int))
    w = df.pivot_table(index="X", columns=["d", "rep"], values=m)
    w.columns = [f"{d:g}A_rep{r}" for d, r in w.columns]
    w.index.name = {"f": "occupancy_pct", "n": "delays"}[x]
    w.to_csv(f"{OUT}/csv/{name}.csv", float_format="%.4g")


prism_reps(occ, "f", "e", "prism_part2a_occupancy_lifetime_reps", 100)
prism_reps(occ, "f", "p", "prism_part2a_occupancy_population_reps", 100)
prism_reps(dly, "n", "e", "prism_part2b_delays_lifetime_reps")
prism_reps(dly, "n", "p", "prism_part2b_delays_population_reps")

# ---------- 2d: fixed beamtime ----------------------------------------------------------------------
sb = summ(B, ["d", "b", "n"])
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4), constrained_layout=True)
for d in RES:
    line(ax[0], sb[(sb.d == d) & (sb.n == 28)], "b", "e", COL[d], f"{d:.1f} Å", offs[d])
    line(ax[1], sb[(sb.d == d) & (sb.b == 32)], "n", "e", COL[d], f"{d:.1f} Å", offs[d])
    line(ax[2], sb[(sb.d == d) & (sb.b == 8)], "n", "e", COL[d], f"{d:.1f} Å", offs[d])
deco(ax[0], "beamtime (units of one donor-quality dataset)", "lifetime error (%)")
deco(ax[1], "number of delays", "lifetime error (%)")
deco(ax[2], "number of delays", "lifetime error (%)")
for a in ax:
    a.minorticks_off()
ax[0].set_xticks([4, 8, 16, 32, 64, 128, 256], ["4", "8", "16", "32", "64", "128", "256"])
for a in ax[1:]:
    a.set_xticks([8, 10, 14, 20, 28, 40, 60, 80], ["8", "10", "14", "20", "28", "40", "60", "80"])
ax[0].set_title("(a) more beamtime, 28 delays"); ax[1].set_title("(b) how to spend 32 units")
ax[2].set_title("(c) how to spend 8 units"); ax[0].legend(fontsize=7)
fig.suptitle("2d draft: fixed beamtime, qFo–Fo, b = 30 %, median and IQR of 10 replicates", x=0.01, ha="left")
fig.savefig(f"{OUT}/fig_part2d.pdf"); fig.savefig(f"{OUT}/fig_part2d.png", dpi=150)
prism(sb[sb.n == 28], "b", "e", "prism_part2d_budget_28delays_lifetime")
prism(sb[sb.b == 32], "n", "e", "prism_part2d_delays_budget32_lifetime")
prism(sb[sb.b == 8], "n", "e", "prism_part2d_delays_budget8_lifetime")
need = pd.DataFrame({d: [sb[(sb.d == d) & (sb.n == n) & (sb.e_med <= 10)].b.min() for n in sorted(sb.n.unique())]
                     for d in RES}, index=pd.Index(sorted(sb.n.unique()), name="delays"))
need.columns = [f"{d:g}A" for d in RES]
need.to_csv(f"{OUT}/csv/prism_part2d_budget_needed.csv")

# ---------- 2c: data quality ------------------------------------------------------------------------
# quality grid only: in the beamtime grid the dark is measured far better than each delay, so the dark-vs-dark
# R_iso understates the noise per delay
allq = Qn[(Qn.f <= 0.5) & (Qn.n == 28)]          # delays are 2b; R_iso does not depend on them
cell = allq.groupby("point").agg(d=("d", "first"), ratio=("ratio", "median"), e=("e", "median"), p=("p", "median")).reset_index()
on = Qn[(Qn.d == 2.0) & (Qn.n == 28) & (Qn.f <= 0.5) & Qn.k.isin([0.5, 1, 2, 4, 6, 8])]
son = summ(on, ["f", "k"])
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.4), constrained_layout=True)
for d in RES:
    c = cell[cell.d == d]
    ax[0].plot(c.ratio, c.e, "o", ms=3, alpha=0.7, color=COL[d], label=f"{d:.1f} Å")
deco(ax[0], "signal-to-noise ratio\nR$_{iso}$(light–dark) / R$_{iso}$(dark–dark)", "lifetime error (%), median of cell")
ax[0].axvline(1, color="#888", lw=0.8)
ax[0].legend(fontsize=7, markerscale=1.3)
ax[0].set_title("(a) all quality-grid cells, b ≤ 50 %, 28 delays")
fcol = dict(zip([0.05, 0.1, 0.2, 0.3, 0.5], ["#d55181", "#c98500", "#1baf7a", "#2a78d6", "#0b3c7d"]))
for f, cc in fcol.items():
    s = son[son.f == f]
    line(ax[1], s, "k", "e", cc, f"{100 * f:g} %")
deco(ax[1], "noise level (× donor errors)", "lifetime error (%)")
ax[1].set_xticks([0.5, 1, 2, 4, 6, 8], ["0.5", "1", "2", "4", "6", "8"]); ax[1].minorticks_off()
ax[1].legend(fontsize=7, title="occupancy b", title_fontsize=7)
ax[1].set_title("(b) occupancy × noise, 2.0 Å, 28 delays")
fig.suptitle("2c draft: data quality, qFo–Fo", x=0.01, ha="left")
fig.savefig(f"{OUT}/fig_part2c.pdf"); fig.savefig(f"{OUT}/fig_part2c.png", dpi=150)
for d in RES:
    cell[cell.d == d][["ratio", "e"]].rename(columns={"e": f"{d:g}A"}).to_csv(
        f"{OUT}/csv/prism_part2c_ratio_{d:g}A.csv", index=False, float_format="%.4g")
w = son.assign(b_pct=100 * son.f)
prism(w, "k", "e", "prism_part2c_occ_noise_lifetime", series="b_pct")
r = on[on.f.isin([0.05, 0.1, 0.2, 0.3, 0.5])]
r = r.assign(rep=r.groupby(["f", "k"]).seed.rank(method="first").astype(int))
r = r.pivot_table(index="k", columns=["f", "rep"], values="e")
r.columns = [f"b{100 * f:g}_rep{i}" for f, i in r.columns]
r.index.name = "noise_level"
r.to_csv(f"{OUT}/csv/prism_part2c_occ_noise_lifetime_reps.csv", float_format="%.4g")

# numbers for the text
print("2a lowest b with median lifetime error <= 10 %:",
      {d: so[(so.d == d) & (so.e_med <= 10)].b_pct.min() for d in RES})
print("2b fewest delays with median <= 10 %:", {d: sd[(sd.d == d) & (sd.e_med <= 10)].n.min() for d in RES})
print("2d beamtime needed at 28 delays:", need.loc[28].to_dict())
for lo, hi in [(0, 0.3), (0.3, 0.5), (0.5, 1), (1, 99)]:
    c = cell[(cell.ratio >= lo) & (cell.ratio < hi)]
    print(f"2c ratio {lo}-{hi}: {len(c)} cells, median e {c.e.median():.1f} %, cells <= 10 %: {(c.e <= 10).mean():.0%}")
print("error-free occupancy/delays max lifetime error:", round(Qef[Qef.f <= 0.5].e.max(), 2))
