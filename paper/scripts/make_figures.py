"""Figures for the paper, redrawn at print size from stored results.

Run from the repository root, after reanalysis.py:
    .venv/bin/python paper/scripts/make_figures.py
Figure 1 re-runs two short resolve() fits; the others only read stored results.
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import datasets as ds  # noqa: E402
import lowrank as lr  # noqa: E402
import resolve as rs  # noqa: E402

OUT = "paper/planning/drafts/old_figures"  # superseded figures (not in the paper)
BLUE, ORANGE, GREEN, AMBER, PINK, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#c98500", "#d55181", "#8a8a85"
INK2, GRID = "#5f5f5a", "#ececea"
STATE = {"dark*": GREY, "I1": BLUE, "I2": ORANGE, "I3": GREEN, "I4": AMBER, "I5": PINK}
W = 6.5  # inches
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
                     "lines.linewidth": 1.4, "lines.markersize": 3.5, "savefig.dpi": 400,
                     "legend.frameon": False, "font.family": "DejaVu Sans"})


def save(name, table):
    """One CSV per panel, ASCII headers, blank for missing: imports cleanly into GraphPad Prism."""
    os.makedirs(f"{OUT}/csv", exist_ok=True)
    pd.DataFrame(table).to_csv(f"{OUT}/csv/{name}.csv", index=False, float_format="%.6g")


def clean(ax, grid=True):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9a9a95")
    ax.tick_params(colors=INK2, length=2.5)
    if grid:
        ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def fig_examples():
    cases = []
    X, tr = ds.d3_photocycle4(ground=(450, 35, 1.0))
    cases.append(("(a) Difference data, 4-state cycle", X, tr, dict(g=lr.gaussian_spectra(tr["wl"], [450], 35, 1.0)[:, 0]), 2.3))
    K = lr.K_from_edges(3, [(0, 1, 1.0), (1, 0, 1.0), (1, 2, 0.05)])
    X, tr = ds.make(K, [1, 0, 0], [450, 530, 610])
    cases.append(("(b) Reversible step, 1 ⇄ 2 → 3", X, tr, {}, 1.3))
    hues = [BLUE, ORANGE, GREEN, PINK]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.5))
    stats = {}
    for ax, (title, X, tr, kw, step) in zip(axes, cases):
        n = tr["K"].shape[0]
        r = rs.resolve(X, tr["t"], n=n, p0=tr["p0"], n_random=60, **kw)
        lo, hi = r["band_A"]
        A = r["A"] / np.abs(r["A"]).max(0)
        perm, _, _ = lr.match(r["A"].T, tr["A"].T)
        At = tr["A"][:, perm]
        At = At / np.abs(At).max(0)
        tag = "fig2a_difference_data" if title.startswith("(a)") else "fig2b_reversible_step"
        tab = {"wavelength_nm": tr["wl"]}
        for i in range(n):
            tab[f"state{i + 1}_estimate"] = A[:, i]
            tab[f"state{i + 1}_truth"] = At[:, i]
            tab[f"state{i + 1}_band_low"] = lo[:, i]
            tab[f"state{i + 1}_band_high"] = hi[:, i]
        save(tag, tab)
        off = 0
        for i in range(n):
            ax.fill_between(tr["wl"], lo[:, i] + off, hi[:, i] + off, color=hues[i], alpha=0.2, lw=0)
            ax.plot(tr["wl"], A[:, i] + off, color=hues[i], lw=1.4, label="point estimate" if i == 0 else None)
            ax.plot(tr["wl"], At[:, i] + off, color="black", lw=0.7, ls="--", label="truth" if i == 0 else None)
            ax.text(704, off, f"state {i + 1}", fontsize=7, va="center", color=INK2)
            ax.axhline(off, color="0.88", lw=0.5, zorder=0)
            off -= step
        ax.set_title(title)
        ax.set_yticks([])
        ax.set_xlabel("wavelength (nm)")
        ax.set_xlim(400, 745)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9a9a95")
        s = lr.score(tr, r["A"], r["P"])
        stats[title] = dict(err=s["err_A"], spread=r["spread"], lof=r["lof"], alpha=r["alpha"],
                            ranges={f"{i + 1}->{j + 1}": v for (i, j), v in rs.rate_constant_ranges(r).items()})
    axes[1].legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=1)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_examples.pdf")
    json.dump(stats, open("paper/fig2_stats.json", "w"), indent=1, ensure_ascii=False)
    print(stats)


def fig_crystal():
    rows = json.load(open("results/crystal.json"))
    FS = [0.05, 0.1, 0.2, 0.4, 0.8]
    act = [r for r in rows if r["which"] == "X_map" and r["noise"] == 0.01 and r["move"] == 1.0]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.2))
    save("fig3a_number_of_states", {"activation_f": FS,
         "rank_amplitudes_mean": [np.mean([r["amplitude_rank"] for r in act if r["f"] == f]) for f in FS],
         "rank_maps_mean": [np.mean([r["map_rank"] for r in act if r["f"] == f]) for f in FS], "true_rank": [3] * len(FS)})
    save("fig3b_scale_factor", {"activation_f": FS,
         **{f"alpha_seed{sd}": [next(r["Constrained kinetic"]["alpha"] for r in act if r["f"] == f and r["seed"] == sd) for f in FS]
            for sd in sorted({r["seed"] for r in act})},
         "line_alpha_eq_f": FS, "line_alpha_eq_f_over_2": [f / 2 for f in FS]})
    drk = np.mean([r["cc_dark"] for r in act], axis=0)
    save("fig3c_extrapolated_maps", {"snr": [r["snr"] for r in act], "activation_f": [r["f"] for r in act], "seed": [r["seed"] for r in act],
         **{f"I{i + 1}_cc": [r["Constrained kinetic"]["cc_ext"][i] for r in act] for i in range(3)},
         **{f"I{i + 1}_dark_map_cc": [drk[i]] * len(act) for i in range(3)}})
    ax = axes[0]
    ax.plot(FS, [np.mean([r["amplitude_rank"] for r in act if r["f"] == f]) for f in FS], "s-", color=ORANGE, label="Fo−Fo amplitudes")
    ax.plot(FS, [np.mean([r["map_rank"] for r in act if r["f"] == f]) for f in FS], "o-", color=BLUE, label="difference maps")
    ax.axhline(3, color=GREY, lw=0.8, ls=":")
    ax.text(0.052, 3.1, "true: 3", color=INK2, fontsize=7)
    ax.set_xscale("log"); ax.set_xticks(FS, [str(f) for f in FS]); ax.minorticks_off()
    ax.set_yticks([2, 3, 4, 5]); ax.set_ylim(1.5, 5.8)
    ax.set_xlabel("activation fraction $f$"); ax.set_ylabel("states found (rank)")
    ax.set_title("(a) Number of states"); ax.legend(loc="upper left")
    ax = axes[1]
    fs = [r["f"] for r in act]
    xx = np.array([0.04, 1.0])
    ax.plot(xx, xx, color="0.72", lw=0.8); ax.plot(xx, xx / 2, color="0.35", lw=0.8, ls="--")
    ax.plot(fs, [r["Constrained kinetic"]["alpha"] for r in act], "o", color=BLUE, ms=3)
    ax.text(0.33, 0.47, r"$\hat\alpha=f$", color=INK2, fontsize=7, ha="right")
    ax.text(0.45, 0.145, r"$\hat\alpha=f/2$", color=INK2, fontsize=7)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(FS, [str(f) for f in FS]); ax.minorticks_off()
    ax.set_yticks([0.03, 0.1, 0.3], ["0.03", "0.1", "0.3"])
    ax.set_xlabel("activation fraction $f$"); ax.set_ylabel(r"recovered $\hat\alpha$"); ax.set_title(r"(b) Scale factor")
    ax = axes[2]
    dark = np.mean([r["cc_dark"] for r in act], axis=0)
    for i, (c, m) in enumerate(zip([BLUE, ORANGE, GREEN], "o^s")):
        ax.plot([r["snr"] for r in act], [r["Constrained kinetic"]["cc_ext"][i] for r in act], m, color=c, ms=3, label=f"I{i + 1}")
        ax.axhline(dark[i], color=c, lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 5], ["0.5", "1", "2", "5"]); ax.minorticks_off()
    ax.set_ylim(0.3, 1.03); ax.set_xlabel("Fo−Fo signal-to-noise"); ax.set_ylabel("map CC with truth")
    ax.set_title("(c) Extrapolated maps"); ax.legend(loc=(0.55, 0.12), title="dashed: dark map", title_fontsize=6.5)
    for a in axes:
        clean(a)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(f"{OUT}/fig3_crystal.pdf")


def fig_delays():
    r = pd.DataFrame(json.load(open("results/crystal_timepoints.json")))
    r["cc3"] = [c[2] if isinstance(c, list) and len(c) > 2 else np.nan for c in r.cc_ext]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.2))
    style = {"A": (BLUE, "o-", "A: fixed data per delay"), "B": (ORANGE, "s-", "B: fixed total beamtime"),
             "D": (GREEN, "^-", "D: random rates (8)")}
    tabA, tabB = {}, {}
    for sc in style:
        g = r[(r.scenario == sc) & (r.spacing == "log")].groupby("n")
        tabA[f"scenario_{sc}"], tabB[f"scenario_{sc}"] = g.rate_err.max(), g.cc3.min()
    save("fig4a_worst_rate_error", pd.DataFrame(tabA).rename_axis("n_delays").reset_index())
    save("fig4b_worst_I3_cc", pd.DataFrame(tabB).rename_axis("n_delays").reset_index())
    g = r[(r.scenario == "A") & (r.spacing == "log")].groupby("n")
    save("fig4c_counting_states", pd.DataFrame({"noise_unknown_GD": g.map_rank.mean(), "noise_known": g.rank_sigma.mean()}).rename_axis("n_delays").reset_index())
    for sc, (c, st, lab) in style.items():
        g = r[(r.scenario == sc) & (r.spacing == "log")].groupby("n")
        axes[0].plot(g.rate_err.max().index, g.rate_err.max().values, st, color=c, label=lab)
        axes[1].plot(g.cc3.min().index, g.cc3.min().values, st, color=c, label=lab)
    g = r[(r.scenario == "A") & (r.spacing == "log")].groupby("n")
    axes[2].plot(g.map_rank.mean().index, g.map_rank.mean().values, "s-", color=GREY, label="noise unknown (Gavish–Donoho)")
    axes[2].plot(g.rank_sigma.mean().index, g.rank_sigma.mean().values, "o-", color=BLUE, label="noise known (dark–dark map)")
    axes[0].set_yscale("log"); axes[0].axhline(0.05, color=GREY, lw=0.8, ls=":"); axes[0].set_ylim(3e-3, 3000)
    axes[0].set_yticks([0.01, 0.1, 1, 10, 100], ["1%", "10%", "100%", "1000%", "$10^4$%"])
    axes[0].set_ylabel("worst rate error"); axes[0].set_title("(a) Rates"); axes[0].legend(loc="upper right")
    axes[1].set_ylabel("worst I3 map CC"); axes[1].set_title("(b) Last intermediate"); axes[1].set_ylim(0.3, 1.02)
    axes[2].set_ylabel("states found (mean; true 3)"); axes[2].set_title("(c) Counting states")
    axes[2].set_ylim(0, 4); axes[2].set_yticks([0, 1, 2, 3, 4]); axes[2].legend(loc=(0.12, 0.03), fontsize=6)
    for a in axes:
        a.set_xscale("log"); a.set_xticks([3, 5, 10, 20, 50], ["3", "5", "10", "20", "50"]); a.minorticks_off()
        a.set_xlabel("number of delays"); clean(a)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(f"{OUT}/fig4_delays.pdf")


def fig_ttcarh():
    run = "pdb_modelling/f1.00_clean_darkstart"
    a = json.load(open(f"{run}/analysis_cofactor.json"))["cofactor"]
    pop = list(csv.DictReader(open(f"{run}/populations.csv")))
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.35), gridspec_kw=dict(width_ratios=[1, 1.5, 1]))
    ax = axes[0]
    sv = a["singular_values"]
    x = np.arange(1, 13)
    save("fig5a_singular_values", {"component": x, "fofo_maps": sv["Fo-Fo maps"][:12], "fofo_amplitudes": sv["Fo-Fo amplitudes"][:12],
         "complex_differences": sv["true complex differences"][:12]})
    ax.plot(x, sv["Fo-Fo maps"][:12], "o-", color=BLUE, label="Fo−Fo maps")
    ax.plot(x, sv["Fo-Fo amplitudes"][:12], "s-", color=ORANGE, label="Fo−Fo amplitudes")
    ax.plot(x, sv["true complex differences"][:12], "k:", lw=1, label="complex differences")
    ax.axvline(5.5, color=GREY, lw=0.7, ls="--")
    ax.set_yscale("log"); ax.set_xticks([1, 5, 10]); ax.set_xlabel("component"); ax.set_ylabel("singular value / first")
    ax.set_ylim(1e-7, 3); ax.set_title("(a) Singular values"); ax.legend(loc="center right", fontsize=6)
    ax = axes[1]
    tkey = [k for k in pop[0] if k.lower().startswith(("t", "delay", "time"))][0]
    t = np.array([float(p[tkey]) for p in pop])
    names = a["kin_states"]
    P = np.array(a["P_found_all"])
    tab = {"delay_s": t}
    for i, n in enumerate(names):
        col = [k for k in pop[0] if k.replace("*", "").lower().startswith(n.replace("*", "").lower())]
        if col:
            tab[f"{n.replace('*', '')}_truth"] = [float(p[col[0]]) for p in pop]
        tab[f"{n.replace('*', '')}_recovered"] = P[i]
    save("fig5b_populations", tab)
    for i, n in enumerate(names):
        col = [k for k in pop[0] if k.replace("*", "").lower().startswith(n.replace("*", "").lower())]
        c = STATE.get(n, GREY)
        if col:
            y = np.array([float(p[col[0]]) for p in pop])
            ax.plot(t, y, color=c, lw=1)
        ax.plot(t, P[i], "o", color=c, ms=2.2, label=n.replace("dark*", "dark"))
    ax.set_xscale("log"); ax.set_xlabel("delay (s)"); ax.set_ylabel("fraction of activated molecules")
    ax.set_ylim(-0.03, 1.2); ax.set_title("(b) Populations")
    ax.legend(ncol=6, loc="upper center", fontsize=6, columnspacing=0.6, handletextpad=0.1)
    ax = axes[2]
    y = np.arange(5)
    save("fig5c_intermediate_maps", {"state": [f"I{i + 1}" for i in y], "pdb": ["9S08", "9S09", "9S0A", "9S0B", "9S0J"],
         "dark_map_cc": a["cc_dark"], "extrapolated_cc": a["cc_ext"]})
    ax.hlines(y, a["cc_dark"], a["cc_ext"], color=BLUE, lw=1)
    ax.plot(a["cc_dark"], y, "o", mfc="white", mec=BLUE, ms=4, label="dark map alone")
    ax.plot(a["cc_ext"], y, "o", color=BLUE, ms=4, label="extrapolated")
    ax.set_yticks(y, [f"I{i + 1}" for i in y]); ax.invert_yaxis(); ax.set_xlabel("map CC with truth")
    ax.set_xlim(0.84, 1.0); ax.set_ylim(5.6, -0.5); ax.set_title("(c) Intermediate maps"); ax.legend(loc="lower center", fontsize=6.5)
    for a_ in axes:
        clean(a_)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(f"{OUT}/fig5_ttcarh.pdf")


def fig_sweeps():
    def noisy(name, key):
        return pd.DataFrame(json.load(open(f"pdb_modelling/sweeps/{name}_noisy.json"))).groupby(key)
    fig, axes = plt.subplots(2, 2, figsize=(W, 3.5), sharex="col")
    for col, (name, key) in enumerate((("delays", "n_delays"), ("activation", "f"))):
        g = noisy(name, key)
        p = pd.DataFrame(json.load(open(f"pdb_modelling/sweeps/{name}.json"))).sort_values(key)
        x = np.array(sorted(g.groups))
        raw = pd.DataFrame(json.load(open(f"pdb_modelling/sweeps/{name}_noisy.json")))
        tag = "fig6a_delays" if col == 0 else "fig6b_activation"
        summ = {key: x}
        for m in ("life_err_pct", "dmap_cc", "ext_cc", "oracle_cc", "dark_cc"):
            summ[f"{m}_median"], summ[f"{m}_q1"], summ[f"{m}_q3"] = g[m].median().values, g[m].quantile(.25).values, g[m].quantile(.75).values
            summ[f"{m}_error_free"] = p.set_index(key)[m].reindex(x).values
            piv = raw.pivot(index=key, columns="seed", values=m)
            piv.columns = [f"rep{c}" for c in piv.columns]
            save(f"{tag}_{m}_replicates", piv.reset_index())
        save(f"{tag}_summary", summ)
        ax = axes[0, col]
        ax.fill_between(x, g.life_err_pct.quantile(.25), g.life_err_pct.quantile(.75), color=BLUE, alpha=.2, lw=0)
        ax.plot(x, g.life_err_pct.median(), "o-", color=BLUE, label="with errors (median, IQR)")
        ax.plot(p[key], p.life_err_pct, "--", color=GREY, label="error-free")
        ax.axhline(10, color=GREY, lw=.7, ls=":"); ax.set_yscale("log")
        ax = axes[1, col]
        for m, c, lab, st in (("ext_cc", ORANGE, "extrapolated map", "s-"), ("dmap_cc", BLUE, "difference map", "o-")):
            ax.fill_between(x, g[m].quantile(.25), g[m].quantile(.75), color=c, alpha=.2, lw=0)
            ax.plot(x, g[m].median(), st, color=c, label=lab)
        ax.plot(x, g.oracle_cc.median(), color="k", lw=.8, ls="-.", label="oracle (true populations)")
        ax.plot(x, g.dark_cc.median(), color=ORANGE, lw=.8, ls=":", label="dark map alone")
        ax.set_ylim(0, 1)
    axes[0, 0].set_ylabel("worst lifetime error (%)"); axes[1, 0].set_ylabel("map CC, worst state")
    axes[0, 0].set_title("(a) Number of delays, 30% activation"); axes[0, 1].set_title("(b) Activation, 28 delays")
    axes[0, 0].legend(loc="upper right"); axes[1, 1].legend(loc="lower right", fontsize=6.5)
    for a in axes[1, 0], axes[0, 0]:
        a.set_xscale("log"); a.set_xticks([6, 8, 10, 15, 20, 28, 40], ["6", "8", "10", "15", "20", "28", "40"]); a.minorticks_off()
    for a in axes[1, 1], axes[0, 1]:
        a.set_xscale("log"); a.set_xticks([.05, .1, .2, .3, .5, .7, 1], ["5", "10", "20", "30", "50", "70", "100"]); a.minorticks_off()
    axes[1, 0].set_xlabel("number of delays"); axes[1, 1].set_xlabel("activation (%)")
    for a in axes.flat:
        clean(a)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig6_sweeps.pdf")


def fig_design():
    N = json.load(open("paper/numbers.json"))
    d, ac = pd.DataFrame(N["delays"]), pd.DataFrame(N["activation"])
    res = sorted(d.dmin.unique())
    fig, axes = plt.subplots(3, 2, figsize=(W, 6.4), gridspec_kw=dict(height_ratios=[1.1, 1.1, .9]))

    def heat(ax, t, col, vmax, ylab, title, csvname, fmt="{:.0f}"):
        pv = t.pivot(index="x", columns="dmin", values=col)
        out = pv.copy()
        out.columns = [f"{c:g}A" for c in pv.columns]
        save(csvname, out.rename_axis("delays_or_activation").reset_index())
        ax.imshow(pv.values, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=vmax)
        for (i, j), v in np.ndenumerate(pv.values):
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5, color="white" if v > .6 * vmax else "#222")
        ax.set_xticks(range(len(res)), [f"{r:g}" for r in res]); ax.set_yticks(range(len(pv)), ylab)
        ax.set_title(title); ax.set_xlabel("resolution (Å)"); ax.tick_params(length=0, colors=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
    dl = [f"{x:g}" for x in sorted(d.x.unique())]
    al = [f"{100 * x:g}%" for x in sorted(ac.x.unique())]
    heat(axes[0, 0], d, "k10", 10, dl, "(a) Runs of 10 with all lifetimes within 10%", "fig7a_delays_within10pct")
    axes[0, 0].set_ylabel("delays (30% activation)")
    heat(axes[0, 1], ac, "k10", 10, al, "(b) As (a), against activation", "fig7b_activation_within10pct")
    axes[0, 1].set_ylabel("activation (28 delays)")
    heat(axes[1, 0], d, "k20", 10, dl, "(c) Runs of 10 with all lifetimes within 20%", "fig7c_delays_within20pct")
    axes[1, 0].set_ylabel("delays (30% activation)")
    heat(axes[1, 1], ac, "rank_median", 6, al, "(d) Median rank estimate (true signal rank 5)", "fig7d_activation_rank")
    axes[1, 1].set_ylabel("activation (28 delays)")

    full = []
    for grid, t in (("delays", d), ("activation", ac)):
        for r in t.to_dict("records"):
            full.append(dict(grid=grid, resolution_A=r["dmin"], delays_or_activation=r["x"], n_runs=r["n"],
                             within10=r["k10"], within20=r["k20"], within30=r["k30"], within50=r["k50"],
                             within10_ci95_low=r["ci10"][0], within10_ci95_high=r["ci10"][1],
                             rank_median=r["rank_median"], rank_min=r["rank_min"], rank_max=r["rank_max"]))
    save("fig7_all_grid_points", full)
    ps0 = N["per_step_within10_baseline"]
    save("fig7e_each_lifetime", {"resolution_A": res, **{s.replace("→", "_to_"): [10 * ps0[str(r)][s] for r in res] for s in next(iter(ps0.values()))}})
    b0 = d[d.x == 28].sort_values("dmin")
    save("fig7f_tolerance", {"resolution_A": b0.dmin.values, **{f"within{th}pct": b0[f"k{th}"].values for th in (10, 20, 30, 50)}})
    ax = axes[2, 0]
    ps = N["per_step_within10_baseline"]
    steps = list(next(iter(ps.values())))
    for s, c, m in zip(steps, [GREY, BLUE, ORANGE, GREEN, AMBER], "ov^sD"):
        ax.plot(res, [10 * ps[f"{r}"][s] for r in res], m + "-", color=c, label=s, ms=3)
    ax.set_xlabel("resolution (Å)"); ax.set_ylabel("runs of 10 within 10%"); ax.set_ylim(0, 11)
    ax.set_title("(e) Each lifetime, 28 delays, 30% activation"); ax.legend(ncol=2, loc="lower left", fontsize=6.5); clean(ax)
    ax = axes[2, 1]
    b = d[d.x == 28].sort_values("dmin")
    for th, c, m in ((10, BLUE, "o"), (20, ORANGE, "s"), (30, GREEN, "^"), (50, AMBER, "D")):
        ax.plot(b.dmin, b[f"k{th}"], m + "-", color=c, ms=3, label=f"within {th}%")
    ax.set_xlabel("resolution (Å)"); ax.set_ylabel("runs of 10"); ax.set_ylim(0, 11)
    ax.set_title("(f) Sensitivity to the tolerance, same setting"); ax.legend(loc="lower left", fontsize=6.5); clean(ax)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig7_design.pdf")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_crystal(); fig_delays(); fig_ttcarh(); fig_sweeps(); fig_design(); fig_examples()
