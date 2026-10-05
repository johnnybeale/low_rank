"""How many delays does a time-resolved Fo-Fo series need?

Same toy crystal as crystal.py (I1 -> I2 -> I3, rates 1.0 and 0.03, f = 0.2),
delays log-spaced over the same window (10^-1.5 .. 10^3), N = 3 .. 50.

  A  fixed data per delay:   per-delay noise as in crystal.py (0.01), so more
                             delays = more beamtime
  B  fixed total beamtime:   the 20-delay budget split over N delays, so the
                             per-delay noise is 0.01 sqrt(N / 20)
  C  spacing at small N:     log- vs linearly-spaced delays at fixed data per delay
  D  unknown kinetics:       as A, but the true rates are random per seed
                             (k1 = 10^U(-1, 1), k2 = k1 / 10^U(1, 2.5)), so the
                             fixed log grid is not tuned to them

The dark dataset keeps noise 0.01 throughout (it is usually measured well).

Run:  .venv/bin/python crystal_timepoints.py -> results/crystal_timepoints.json,
                                               figures/crystal_timepoints.png
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import crystal as cx
import lowrank as lr

NS = [3, 4, 5, 6, 8, 10, 15, 20, 30, 50]
SEEDS = range(4)
F_ACT = 0.2
LO, HI = -1.5, 3.0


def delays(n, spacing="log"):
    if spacing == "log":
        return np.logspace(LO, HI, n)
    return np.linspace(10**LO, 10**HI, n)


def random_rates(seed):
    rng = np.random.default_rng(500 + seed)
    k1 = 10 ** rng.uniform(-1, 1)
    return [k1, k1 / 10 ** rng.uniform(1, 2.5)]


def job(args):
    scenario, n, spacing, seed = args
    noise = 0.01 if scenario in ("A", "C", "D") else 0.01 * np.sqrt(n / 20)
    rates = random_rates(seed) if scenario == "D" else cx.RATES
    d = cx.simulate(f_act=F_ACT, noise=noise, noise_dark=0.01, seed=seed, times=delays(n, spacing),
                    rates=rates)
    # rank with the map noise known, as from a dark-dark difference map
    sig_map = float(np.std(d["X_map"] - d["X_map_true"]))
    out = dict(scenario=scenario, n=n, spacing=spacing, seed=seed, noise=noise, snr=d["snr"],
               true_rates=list(rates), rank_sigma=lr.estimate_rank(d["X_map"], sig_map))
    try:
        o = cx.analyse(d, n_random=30, seed=seed)
        c = o["Constrained kinetic"]
        out.update(ok=True, err_A=c["err_A"], alpha_over_f=c["alpha"] / F_ACT, rate_err=c["rate_err"],
                   rates=c["rates"], cc_ext=c["cc_ext"], spread=c["spread"], lof=c["lof"],
                   map_rank=o["map_rank"], err_TF=o["Target fit"]["err_A"])
    except Exception as e:  # noqa: BLE001 -- record failures (e.g. too few delays to fit)
        out.update(ok=False, error=repr(e))
    return out


def agg(rows, scenario, key, spacing="log", fn=np.median):
    out = []
    for n in NS:
        v = [r[key] for r in rows if r["scenario"] == scenario and r["n"] == n
             and r["spacing"] == spacing and r.get("ok")]
        out.append(fn(v) if v else np.nan)
    return np.array(out)


def plot(rows):
    BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a85"
    styles = {"A": (BLUE, "A: fixed data per delay"),
              "B": (ORANGE, "B: fixed total beamtime"),
              "D": (AQUA, "D: random rates (8 seeds)")}
    for r in rows:
        if r.get("ok"):
            r["cc3"] = r["cc_ext"][2]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for ax, (key, ylab, title, ylim, logy) in zip(axes[:2], [
            ("rate_err", "max rate error (worst seed)", "Rates: worst-case relative error", (0.002, 10), True),
            ("cc3", "map CC, extrapolated I3 vs truth (worst seed)", "Last intermediate (I3): worst case", (0.3, 1.0), False)]):
        worst = np.max if key == "rate_err" else np.min
        for sc, (col, lab) in styles.items():
            ax.plot(NS, agg(rows, sc, key, fn=worst), "o-", color=col, lw=2, ms=5, label=lab)
        if key == "rate_err":
            ax.axhline(0.05, color=GREY, lw=1, ls=":")
            ax.text(30, 0.058, "5%", fontsize=8, color="0.4")
        else:
            ax.axhline(0.37, color=GREY, lw=1, ls="--")
            ax.text(3.1, 0.39, "dark map alone (0.37)", fontsize=8, color="0.4")
        if logy:
            ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_title(title, fontsize=10, loc="left")
    # number of states found
    ax = axes[2]
    for key, col, lab in (("map_rank", GREY, "Gavish–Donoho (noise unknown)"),
                          ("rank_sigma", BLUE, "noise known (dark–dark map)")):
        ax.plot(NS, agg(rows, "A", key, fn=np.mean), "o-", color=col, lw=2, ms=5, label=lab)
    ax.axhline(3, color=GREY, lw=1, ls=":")
    ax.set_ylim(0, 4)
    ax.set_ylabel("states found (mean of 4 seeds); true 3", fontsize=9)
    ax.set_title("Counting the states", fontsize=10, loc="left")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(NS, [str(n) for n in NS])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("number of delays (log-spaced, 0.03–1000)", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.grid(color="0.93")
        ax.legend(fontsize=8, frameon=False, loc={0: "upper right", 1: "center right", 2: "lower right"}[list(axes).index(ax)])
    fig.suptitle(f"How many delays? Toy Fo−Fo series, f = {F_ACT}, 3 intermediates, 2 rates", fontsize=10)
    fig.tight_layout()
    fig.savefig("figures/crystal_timepoints.png", dpi=130)


if __name__ == "__main__":
    import sys
    if "--plot" in sys.argv:  # replot from saved results
        plot(json.load(open("results/crystal_timepoints.json")))
        sys.exit()
    jobs = [(sc, n, "log", s) for sc in ("A", "B") for n in NS for s in SEEDS]
    jobs += [("C", n, "linear", s) for n in (5, 8, 10, 20) for s in SEEDS]
    jobs += [("D", n, "log", s) for n in NS for s in range(8)]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(job, jobs))
    os.makedirs("results", exist_ok=True)
    json.dump(rows, open("results/crystal_timepoints.json", "w"), indent=1, default=float)
    plot(rows)
    for sc, sp in (("A", "log"), ("B", "log"), ("C", "linear"), ("D", "log")):
        print("==", sc, sp)
        for n in NS:
            rr = [r for r in rows if r["scenario"] == sc and r["n"] == n and r["spacing"] == sp]
            if not rr:
                continue
            ok = [r for r in rr if r.get("ok")]
            if not ok:
                print(f"  N={n:3d} all failed: {rr[0].get('error')}")
                continue
            m = lambda k: np.median([r[k] for r in ok])
            print(f"  N={n:3d} ok {len(ok)}/{len(rr)} noise {rr[0]['noise']:.4f} SNR {m('snr'):.2f} "
                  f"kerr {m('rate_err'):.3f} [{min(r['rate_err'] for r in ok):.3f}-{max(r['rate_err'] for r in ok):.3f}] "
                  f"errA {m('err_A'):.3f} TF {m('err_TF'):.3f} a/f {m('alpha_over_f'):.2f} "
                  f"cc {np.round(np.median([r['cc_ext'] for r in ok], 0), 3).tolist()} "
                  f"min cc3 {min(r['cc_ext'][2] for r in ok):.3f} rank GD {[r['map_rank'] for r in ok]} σ {[r['rank_sigma'] for r in rr]} "
                  f"spread {m('spread'):.3f} lof {m('lof'):.3f}")
