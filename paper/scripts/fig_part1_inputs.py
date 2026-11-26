"""Part 1 main figure: real-space vs reciprocal-space inputs, TtCarH b = 30 %, 28 delays.
Success = all five lifetimes within 10 % AND largest population error < 0.1 (catches lifetimes
placed on the wrong steps). Noisy: 10 replicates (donor errors); error-free reference marked.
Reads ra_inputs_check/results. -> paper/figures/fig_part1_inputs.pdf + CSVs."""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = [1.0, 1.5, 2.0, 2.5, 3.0]
TOL_T, TOL_P = 10.0, 0.1
GROUPS = {"(a) Real space: difference maps": [("FoFo maps", "Fo–Fo", "#2a78d6", "-"), ("FoFo maps, q-weighted", "qFo–Fo", "#2a78d6", "--")],
          "(b) Reciprocal space: per reflection": [("amplitudes dF", "ΔF", "#c98500", "-"), ("dF / sigma", "ΔF/σ", "#c98500", "--"),
                                                    ("intensities dI", "ΔI", "#d55181", "-"), ("dI / sigma", "ΔI/σ", "#d55181", "--")]}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titlelocation": "left", "legend.frameon": False, "font.family": "DejaVu Sans"})

def ok(v):
    return v.get("status") == "ok" and abs(v["worst"]) <= TOL_T and v["pop_err"] < TOL_P

rows = []
for d in RES:
    for f in glob.glob(f"ra_inputs_check/results/{d:.1f}_*.json"):
        r = json.load(open(f))
        for k, v in r["inputs"].items():
            rows.append(dict(resolution_A=d, seed=r["seed"], input=k, success=ok(v),
                             worst_pct=v.get("worst", np.nan), pop_err=v.get("pop_err", np.nan)))
df = pd.DataFrame(rows)
noisy, ref = df[df.seed >= 0], df[df.seed < 0]
summ = noisy.groupby(["input", "resolution_A"]).agg(n_success=("success", "sum"), n=("success", "size"),
                                                    median_worst_pct=("worst_pct", "median")).reset_index()
summ = summ.merge(ref[["input", "resolution_A", "success"]].rename(columns={"success": "error_free_success"}), on=["input", "resolution_A"])
os.makedirs("paper/figures/csv", exist_ok=True)
summ.to_csv("paper/figures/csv/fig_part1_inputs_success.csv", index=False)

fig, axs = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True)
fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.08, hspace=0.25, wspace=0.18)
for col, (title, members) in enumerate(GROUPS.items()):
    a, b = axs[0, col], axs[1, col]
    for k, lab, c, ls in members:
        s = summ[summ.input == k].sort_values("resolution_A")
        a.plot(s.resolution_A, s.n_success, ls, marker="o", color=c, label=lab, lw=1.6)
        bad = s[~s.error_free_success]
        a.plot(bad.resolution_A, np.full(len(bad), 10.6), "x", color=c, ms=7, mew=1.6, clip_on=False)
        b.plot(s.resolution_A, s.median_worst_pct, ls, marker="o", color=c, label=lab, lw=1.6)
    a.set(title=title, ylabel="runs within tolerance (of 10)", ylim=(-0.3, 11))
    a.set_yticks(range(0, 11, 2))
    a.text(0.99, 0.985, "× above: error-free run fails (wrong mechanism)", transform=a.transAxes, ha="right", va="top", fontsize=6.5, color="#5f5f5a")
    a.legend(loc="lower left", fontsize=7)
    b.set(yscale="log", ylim=(0.5, 5000), xlabel="resolution (Å)", ylabel="median worst lifetime error (%)")
    b.axhline(TOL_T, ls=":", color="k", lw=0.8)
    b.set_title(("(c)" if col == 0 else "(d)") + " Median worst lifetime error, 10 replicates")
    for x in (a, b):
        x.grid(alpha=0.3, lw=0.5); x.set_xticks(RES)
fig.suptitle("Which input? TtCarH, b = 30 %, 28 delays, donor errors.  Tolerance: all lifetimes within 10 % and population error < 0.1",
             x=0.01, y=0.985, ha="left", fontsize=9.5, weight="bold")
fig.savefig("paper/planning/drafts/fig_part1_inputs.pdf"); fig.savefig("paper/planning/drafts/fig_part1_inputs.png", dpi=120)
print(summ.pivot(index="input", columns="resolution_A", values="n_success"))
