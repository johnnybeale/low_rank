"""Part 1a figure: error-free TtCarH (b = 30 %, 28 delays), every input.

Reads ra_inputs_check/results/<d>_-1.json and ra_fofo_alpha/results/{summary,fextr_summary}.json.
Writes paper/figures/fig_part1a.pdf and one CSV per panel in paper/figures/csv/ (GraphPad).
Run from the repository root:  python3 paper/scripts/fig_part1a.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "paper/figures"
RES = [1.0, 1.5, 2.0, 2.5, 3.0]
INPUTS = {"FoFo maps": "Fo–Fo", "FoFo maps, q-weighted": "qFo–Fo", "amplitudes dF": "ΔF", "intensities dI": "ΔI"}
COL = {"Fo–Fo": "#2a78d6", "qFo–Fo": "#1baf7a", "ΔF": "#c98500", "ΔI": "#d55181"}
MARK = {"Fo–Fo": "o", "qFo–Fo": "s", "ΔF": "^", "ΔI": "D"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titlelocation": "left", "legend.frameon": False,
                     "font.family": "DejaVu Sans", "lines.linewidth": 1.3, "lines.markersize": 4.5})


def save(name, df):
    os.makedirs(f"{OUT}/csv", exist_ok=True)
    df.to_csv(f"{OUT}/csv/{name}.csv", index=False, float_format="%.6g")


# ---- error-free inputs x resolution
rows = []
for d in RES:
    r = json.load(open(f"ra_inputs_check/results/{d:.1f}_-1.json"))["inputs"]
    for k, lab in INPUTS.items():
        x = r[k]
        rows.append(dict(resolution_A=d, input=lab, worst_lifetime_err_pct=abs(x["worst"]),
                         population_err=x["pop_err"], mean_diffmap_cc=float(np.mean(x["diff_cc"]))))
ef = pd.DataFrame(rows)

# ---- Xtrapol8 at 1.5 A
s = json.load(open("ra_fofo_alpha/results/summary.json"))
fx = json.load(open("ra_fofo_alpha/results/fextr_summary.json"))["runs"]
worst = lambda v: float(np.max(np.abs(v["lifetime_err_pct"])))
pick = lambda q, st: fx[f"{q} | {st} | face value (alpha = 1)"]
x8 = pd.DataFrame([
    dict(input="Xtrapol8 Fo–Fo", step="per-delay outlier rejection", worst_lifetime_err_pct=worst(s["as_is"]["xtrapol8"]), population_err=s["as_is"]["xtrapol8"]["pop_err"]),
    dict(input="Xtrapol8 Fo–Fo", step="common reflection set", worst_lifetime_err_pct=worst(s["xtrapol8"]), population_err=s["xtrapol8"]["pop_err"]),
    dict(input="Xtrapol8 F_extr", step="per-delay occupancy", worst_lifetime_err_pct=worst(pick("per-delay q (Xtrapol8 best per delay)", "common_set")), population_err=pick("per-delay q (Xtrapol8 best per delay)", "common_set")["pop_err"]),
    dict(input="Xtrapol8 F_extr", step="one common occupancy", worst_lifetime_err_pct=worst(pick("common q = 0.20 (Xtrapol8 median)", "common_set")), population_err=pick("common q = 0.20 (Xtrapol8 median)", "common_set")["pop_err"]),
])
occ = pd.DataFrame([dict(occupancy_rule=lab, b_used=s[k]["alpha"], worst_lifetime_err_pct=worst(s[k]), population_err=s[k]["pop_err"],
                         mean_extrapolated_cc=float(np.mean(s[k]["ext_cc"])))
                    for k, lab in (("xtrapol8", "Xtrapol8 estimate"), ("minimal", "default rule (smallest feasible b)"), ("true", "true b"))])

save("fig_part1a_a_lifetimes", ef.pivot(index="resolution_A", columns="input", values="worst_lifetime_err_pct").reset_index())
save("fig_part1a_b_populations", ef.pivot(index="resolution_A", columns="input", values="population_err").reset_index())
save("fig_part1a_c_xtrapol8_traps", x8)
save("fig_part1a_d_diffmap_cc", ef.pivot(index="resolution_A", columns="input", values="mean_diffmap_cc").reset_index())
save("fig_part1a_xtrapol8_occupancy_rule", occ)

# ---- draft figure
fig, axs = plt.subplots(1, 4, figsize=(13, 3.2), constrained_layout=True)
for lab in INPUTS.values():
    e = ef[ef.input == lab]
    axs[0].plot(e.resolution_A, e.worst_lifetime_err_pct, marker=MARK[lab], color=COL[lab], label=lab)
    axs[1].plot(e.resolution_A, e.population_err, marker=MARK[lab], color=COL[lab], label=lab)
    axs[3].plot(e.resolution_A, e.mean_diffmap_cc, marker=MARK[lab], color=COL[lab], label=lab)
axs[0].plot([1.5], [x8.worst_lifetime_err_pct[1]], "*", ms=9, color="k", label="Xtrapol8 Fo–Fo")
axs[0].plot([1.5], [x8.worst_lifetime_err_pct[3]], "P", ms=7, color="#8a8a85", label="Xtrapol8 F$_{extr}$")
axs[1].plot([1.5], [x8.population_err[1]], "*", ms=9, color="k")
axs[1].plot([1.5], [x8.population_err[3]], "P", ms=7, color="#8a8a85")
axs[0].set(title="(a) Lifetimes", xlabel="resolution (Å)", ylabel="worst lifetime error (%)", ylim=(0, 10))
axs[0].axhline(10, ls=":", color="#8a8a85", lw=0.8)
axs[1].set(title="(b) Mechanism", xlabel="resolution (Å)", ylabel="largest population error", yscale="log", ylim=(1e-3, 2))
axs[1].axhline(0.1, ls=":", color="#8a8a85", lw=0.8)
axs[0].legend(fontsize=6.5, loc="upper left", ncol=2)
# (c) traps
lbl = ["per-delay\nrejection", "common\nset", "per-delay\nb", "common\nb"]
xs = np.arange(4)
axs[2].bar(xs, x8.population_err, color=["#d55181", "#1baf7a"] * 2, width=0.6)
for i, (w, p) in enumerate(zip(x8.worst_lifetime_err_pct, x8.population_err)):
    axs[2].text(i, p * 1.25, f"{w:.0f}%", ha="center", fontsize=6.5)
axs[2].set(title="(c) Xtrapol8 traps (1.5 Å)", ylabel="largest population error", yscale="log", ylim=(1e-3, 3))
axs[2].set_xticks(xs, lbl, fontsize=6.5)
axs[2].text(0.5, 1.6, "Fo–Fo", ha="center", fontsize=7); axs[2].text(2.5, 1.6, "F$_{extr}$", ha="center", fontsize=7)
axs[2].text(0.02, 0.02, "numbers: worst lifetime error", transform=axs[2].transAxes, fontsize=6, color="#5f5f5a")
axs[3].set(title="(d) Difference maps", xlabel="resolution (Å)", ylabel="mean CC with true difference map", ylim=(0.85, 1.0))
for a in axs: a.grid(alpha=0.3, lw=0.5)
fig.savefig("paper/planning/drafts/fig_part1a.pdf"); fig.savefig("paper/planning/drafts/fig_part1a.png", dpi=130)
print(ef.to_string(index=False)); print(x8.to_string(index=False)); print(occ.to_string(index=False))
