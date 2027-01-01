"""Worked example of standard global and target analysis on model transient-absorption data.

Three-state chain A -> B -> C (tau = 1 ps, 20 ps), measured as Delta A with a
ground-state bleach, 1% noise.  The script goes through each standard step:
SVD, global fit (DAS), sequential model (EADS), and shows that a different
assumed scheme fits equally well with different spectra.

Run from the repository root:  .venv/bin/python paper/scripts/ta_tutorial.py
Writes paper/figures/fig1_ta_intro.pdf, paper/figures/csv/fig1*.csv and
paper/ta_numbers.json. Run python -m paper.scripts.ta_figure afterwards to
build the six-panel manuscript figure from these tables.
"""
from __future__ import annotations

import json
import os
import sys
from math import sqrt
from typing import Final

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import datasets as ds  # noqa: E402
import lowrank as lr  # noqa: E402
import resolve as rs  # noqa: E402

OUT = "paper/figures"
CSV = f"{OUT}/csv"
BLUE, ORANGE, GREEN, GREY, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a85", "#d55181"
STATE_C = [BLUE, ORANGE, GREEN]
INK2, GRID = "#5f5f5a", "#ececea"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
                     "lines.linewidth": 1.3, "lines.markersize": 3, "legend.frameon": False,
                     "font.family": "DejaVu Sans"})
GROUND = (500, 40, 1.0)   # ground-state band: centre (nm), width, amplitude
EXCITATION_FRACTION: Final = 1.0  # ds.make subtracts the full ground-state spectrum.
CKD_STARTS: Final = 60
CKD_SEED: Final = 0


class InfeasibleSchemeError(ValueError):
    """A mechanism reported in Section 3.1 fails the CKD constraints."""


def save(name, table):
    os.makedirs(CSV, exist_ok=True)
    pd.DataFrame(table).to_csv(f"{CSV}/{name}.csv", index=False, float_format="%.6g")


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9a9a95")
    ax.tick_params(colors=INK2, length=2.5)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def logt(ax):
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 1, 10, 100, 1000], ["0.01", "0.1", "1", "10", "100", "1000"])
    ax.minorticks_off()
    ax.set_xlabel("delay (ps)")


X, tr = ds.d1_linear3(ground=GROUND)          # Delta A = (S - g) P + noise
t, wl, p0 = tr["t"], tr["wl"], tr["p0"]
g = lr.gaussian_spectra(wl, [GROUND[0]], GROUND[1], GROUND[2])[:, 0]
SADS_true = tr["A"]                            # difference spectra of A, B, C

# 1. SVD
U, s, Vt = np.linalg.svd(X, full_matrices=False)
for i in range(3):                             # sign convention: largest |U| positive
    if U[np.argmax(np.abs(U[:, i])), i] < 0:
        U[:, i] *= -1
        Vt[i] *= -1
rank = lr.estimate_rank(X)

# 2. global fit: sum of exponentials, DAS
gf = lr.global_fit(X, t, 2)
rates, DAS, B = gf["rates"], gf["DAS"], gf["B"]   # rates fastest first; last row of B is the constant
rsv_fit = (np.linalg.lstsq(B.T, Vt[:3].T, rcond=None)[0].T) @ B

# 3. sequential model (correct order) and 4. the same rates in the other order
seq = lr.target_eval(X, t, lr.linear_K, rates, p0)
rev = lr.target_eval(X, t, lr.linear_K, rates[::-1], p0)

# 5. a second dataset whose true mechanism has a reversible step, A <-> B -> C,
#    analysed the standard way with a sequential model
K_rev = lr.K_from_edges(3, [(0, 1, 1.0), (1, 0, 1.0), (1, 2, 0.05)])
X2, tr2 = ds.make(K_rev, [1, 0, 0], [450, 530, 610], ground=GROUND)
gf2 = lr.global_fit(X2, t, 2)
seq2 = lr.target_eval(X2, t, lr.linear_K, gf2["rates"], p0)        # standard sequential analysis
true2 = lr.target_eval(X2, t, lambda r: K_rev, [0.0], p0)           # the true mechanism
g2 = lr.gaussian_spectra(wl, [GROUND[0]], GROUND[1], GROUND[2])[:, 0]
con2 = rs.resolve(
    X2, t, n=len(p0), p0=p0, g=g2, n_random=CKD_STARTS, seed=CKD_SEED,
    alpha_fixed=EXCITATION_FRACTION,
)

# Test the two reverse rates explicitly, independently of the sampled range.
# The fitted decay rates fix k_AB + k_BA + k_BC and k_AB * k_BC.
space = con2["space"]
rate_sum = float(np.sum(space.rates))
rate_product = float(np.prod(space.rates))
checked_schemes: list[dict[str, float]] = []
for reverse_rate in (0.0, float(K_rev[0, 1])):
    forward_sum = rate_sum - reverse_rate
    forward_rate = (forward_sum + sqrt(forward_sum**2 - 4 * rate_product)) / 2
    exit_rate = rate_product / forward_rate
    rate_matrix = lr.K_from_edges(
        len(p0), [(0, 1, forward_rate), (1, 0, reverse_rate), (1, 2, exit_rate)],
    )
    modes = rs._model_M(rate_matrix, p0, space.rates)
    penalty = float(space.infeasibility(space.theta_of(modes), EXCITATION_FRACTION))
    if not penalty < rs.FEAS_TOL:
        msg = f"CKD constraint penalty {penalty} for k_BA={reverse_rate} ps^-1"
        raise InfeasibleSchemeError(msg)
    checked_schemes.append(
        {"k12": forward_rate, "k21": reverse_rate, "k23": exit_rate, "penalty": penalty},
    )

# 6. the same data analysed with the reversible scheme, assuming k12 = k21.  The rate
#    constants follow from the two fitted decay rates: k12 + k21 + k23 = r1 + r2 and
#    k12 k23 = r1 r2; the larger root for k12 is taken.
r1, r2 = gf2["rates"]
k_eq = max(np.roots([2.0, -(r1 + r2), r1 * r2]).real)
K_fit = lr.K_from_edges(3, [(0, 1, k_eq), (1, 0, k_eq), (1, 2, r1 * r2 / k_eq)])
revfit = lr.target_eval(X2, t, lambda r: K_fit, [0.0], p0)


def err(est, true):
    c = np.sum(est * true, 0) / np.sum(est * est, 0)
    return np.linalg.norm(est * c - true, axis=0) / np.linalg.norm(true, axis=0)


def abs_min(S):
    """Most negative value of the absolute spectrum S + g, relative to the ground band."""
    return (S + g[:, None]).min(0) / g.max()


num = dict(rates_true=[1.0, 0.05], rates_fit=rates.tolist(), rank_estimate=int(rank),
           singular_values=(s[:6] / s[0]).tolist(),
           resid_global=gf["resid"], resid_sequential=seq["resid"], resid_reversed=rev["resid"],
           eads_error_correct_order=err(seq["A"], SADS_true).tolist(),
           eads_error_reversed=err(rev["A"], SADS_true).tolist(),
           abs_min_correct=abs_min(seq["A"]).tolist(), abs_min_reversed=abs_min(rev["A"]).tolist(),
           abs_min_true=abs_min(SADS_true).tolist(),
           reversible=dict(k12=1.0, k21=1.0, k23=0.05, lifetimes_fit=(1 / gf2["rates"]).tolist(),
                           resid_sequential=seq2["resid"], resid_true_model=true2["resid"],
                           eads_error=err(seq2["A"], tr2["A"]).tolist(),
                           amplitude_ratio=(np.abs(seq2["A"]).max(0) / np.abs(tr2["A"]).max(0)).tolist(),
                           abs_min_sequential=abs_min(seq2["A"]).tolist(),
                           das_rates=gf2["rates"].tolist(),
                           reversible_fit=dict(k12=k_eq, k21=k_eq, k23=r1 * r2 / k_eq,
                                               resid=revfit["resid"],
                                               eads_error=err(revfit["A"], tr2["A"]).tolist(),
                                               abs_min=abs_min(revfit["A"]).tolist()),
                           constrained=dict(excitation_fraction=EXCITATION_FRACTION,
                                            checked_schemes=checked_schemes,
                                            point_error=lr.score(tr2, con2["A"], con2["P"])["err_A"],
                                            spread=con2["spread"], band_coverage=rs.coverage(con2, tr2),
                                            k21_range=list(rs.rate_constant_ranges(con2).get((1, 0), (0, 0))),
                                            k12_range=list(rs.rate_constant_ranges(con2).get((0, 1), (0, 0))))))
json.dump(num, open("paper/ta_numbers.json", "w"), indent=1)
print(json.dumps(num, indent=1))

# ---------------------------------------------------------------- figure (Introduction, Figure 1)
# Overwrite only this script's tables, preserving the separate Prism, SVD and NMF data.
fig = plt.figure(figsize=(6.5, 5.4))
gs = fig.add_gridspec(4, 2, height_ratios=[3, 0.75, 3, 1], hspace=0.1)
axes = np.empty((2, 2), dtype=object)
axes[0, 0], axes[0, 1] = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
axes[1, 0], axes[1, 1] = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])
raxes = [fig.add_subplot(gs[3, 0], sharex=axes[1, 0]), fig.add_subplot(gs[3, 1], sharex=axes[1, 1])]
tau = [f"{1 / k:.3g} ps" for k in gf2["rates"]] + ["non-decaying"]
ax = axes[0, 0]
v = np.abs(X2).max()
ax.pcolormesh(wl, t, X2.T, cmap="RdBu_r", vmin=-v, vmax=v, shading="auto", rasterized=True)
ax.set_yscale("log"); ax.set_yticks([0.01, 0.1, 1, 10, 100, 1000], ["0.01", "0.1", "1", "10", "100", "1000"])
ax.minorticks_off(); ax.set_xlabel("wavelength (nm)"); ax.set_ylabel("delay (ps)")
ax.set_title("(a) Data, $\\Delta A(\\lambda, t)$ (red +, blue −)")
for s_ in ax.spines.values():
    s_.set_visible(False)
cols = [f"{w:g}nm" for w in wl]
save("fig1a_data_matrix", pd.DataFrame(X2.T, columns=cols).assign(delay_ps=t)[["delay_ps"] + cols])

ax = axes[0, 1]
for i, c in enumerate([BLUE, ORANGE, GREY]):
    ax.plot(wl, gf2["DAS"][:, i], color=c, label=tau[i])
ax.axhline(0, color="0.6", lw=0.5); ax.set_xlabel("wavelength (nm)"); ax.set_ylabel("amplitude")
for i, c in enumerate([BLUE, ORANGE, GREY]):                  # direct labels at each peak
    j = int(np.argmax(gf2["DAS"][:, i]))
    ax.text(wl[j], gf2["DAS"][j, i] + 0.07, tau[i], color=c, fontsize=7, ha="center", va="bottom")
ax.set_ylim(-1.15, 1.3)
ax.set_title("(b) Global fit: decay-associated spectra"); clean(ax)
save("fig1b_DAS", {"wavelength_nm": wl, **{f"DAS_tau_{tau[i].replace(' ', '')}": gf2["DAS"][:, i] for i in range(3)}})

def rms_resid(Xd, A, P):
    """RMS residual over delays at each wavelength, % of the largest |Delta A|."""
    return 100 * np.sqrt(np.mean((Xd - A @ P) ** 2, axis=1)) / np.abs(Xd).max()


noise_pct = 100 * tr2["sigma"] / np.abs(X2).max()
panels = ((axes[1, 0], seq2, tr2["A"], "(c) fit: A→B→C (sequential)", "fig1c_sequential_fit",
           f"residual {100 * seq2['resid']:.2f}%"),
          (axes[1, 1], revfit, tr2["A"], "(d) fit: A⇄B→C ($k_{12}=k_{21}$)", "fig1d_reversible_fit",
           f"residual {100 * revfit['resid']:.2f}%"))
resid_sets = ([(X2, seq2, "sequential", "k")], [(X2, revfit, "reversible", "k")])
for (ax, res, truth, title, name, note), rax, rsets in zip(panels, raxes, resid_sets):
    for i, c in enumerate(STATE_C):
        ax.plot(wl, res["A"][:, i], color=c, label="ABC"[i])
        ax.plot(wl, truth[:, i], "--", color="k", lw=0.7, label="truth" if i == 0 else None)
    ax.axhline(0, color="0.6", lw=0.5); ax.set_ylabel("$\\Delta A$")
    ax.tick_params(labelbottom=False)
    ax.set_title(title); clean(ax)
    ax.text(0.02, 0.97, note, transform=ax.transAxes, fontsize=7, color=INK2, ha="left", va="top")
    ax.set_ylim(-1.1, 1.2)
    ax.legend(loc="lower right", ncol=2, fontsize=6.5)
    save(name, {"wavelength_nm": wl, **{f"EADS_{'ABC'[i]}": res["A"][:, i] for i in range(3)},
                **{f"true_{'ABC'[i]}": truth[:, i] for i in range(3)}, "ground_state_spectrum": g})
    # residual strip: RMS over delays at each wavelength
    rtab = {"wavelength_nm": wl}
    for Xd, r, lab, c in rsets:
        y = rms_resid(Xd, r["A"], r["P"])
        rax.plot(wl, y, color=c, lw=0.9 if c == "k" else 1.3, ls="-" if c == "k" else "--", label=lab)
        rtab[f"rms_residual_pct_{lab.replace(' ', '_')}"] = y
        R = Xd - r["A"] @ r["P"]
        save(f"{name.split('_')[0]}_residual_matrix_{lab.replace(' ', '_')}",
             pd.DataFrame(R.T, columns=cols).assign(delay_ps=t)[["delay_ps"] + cols])
    rtab["noise_level_pct"] = np.full_like(wl, noise_pct, dtype=float)
    save(f"{name.split('_')[0]}_residual", rtab)
    rax.axhline(noise_pct, color=GREY, lw=0.6, ls=":")
    rax.text(wl[-1], noise_pct * 1.15, "noise", color=GREY, fontsize=6, ha="right", va="bottom")
    rax.set_ylim(0, 2 * noise_pct); rax.set_ylabel("RMS resid.\n(%)", fontsize=7)
    rax.set_xlabel("wavelength (nm)"); clean(rax)
    if len(rsets) > 1:
        rax.legend(loc="lower left", ncol=2, fontsize=6, handlelength=1.8)

fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.08, wspace=0.28)
fig.savefig(f"{OUT}/fig1_ta_intro.pdf", dpi=300)
