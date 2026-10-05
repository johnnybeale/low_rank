"""Ground-truth population model for the TtCarH ensembles.

Scheme: a fraction F_ACT of molecules is photo-activated at t = 0; the rest
stays dark throughout.  Activated molecules pass sequentially

  [dark* ->(TAU_FORM)] I1 (9S08, 10 ns) -> I2 (9S09, 300 ns) -> I3 (9S0A, 100 us)
                       -> I4 (9S0B, 3 ms) -> I5 (9S0J, 10 ms)

dark* is an activated molecule that still has the dark structure; it exists only
when DARK_START=1, in which case every molecule starts dark and I1 forms with
lifetime TAU_FORM.  Without it, activated molecules are I1 from t = 0.  Each
later lifetime is the geometric mean of the delays of the two structures it
connects.  No return to dark within the window.

Settings (environment variables):
  F_ACT      activation fraction                         (default 0.3)
  DARK_START 1 = start in dark, finite I1 formation        (default 0)
  TAU_FORM   I1 formation lifetime, s                      (default 1e-9)
  STATE_SET  folder with the state models: states | states_clean (default states)
Outputs go to OUT: this folder for the defaults, otherwise
f<F_ACT>[_clean][_darkstart]/.

Run:  ../.venv/bin/python populations.py  -> OUT/populations.csv, OUT/populations.png
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import lowrank as lr  # noqa: E402

STATES = ["dark", "I1", "I2", "I3", "I4", "I5"]
PDB = {"dark": "9S06", "I1": "9S08", "I2": "9S09", "I3": "9S0A", "I4": "9S0B", "I5": "9S0J"}
STRUCT_DELAY = {"I1": 10e-9, "I2": 300e-9, "I3": 100e-6, "I4": 3e-3, "I5": 10e-3}  # s
F_ACT = float(os.environ.get("F_ACT", "0.3"))
DARK_START = os.environ.get("DARK_START", "0") == "1"
TAU_FORM = float(os.environ.get("TAU_FORM", "1e-9"))
STATE_SET = os.environ.get("STATE_SET", "states")
HERE = os.path.dirname(os.path.abspath(__file__))
_default = abs(F_ACT - 0.3) < 1e-9 and not DARK_START and STATE_SET == "states"
OUT = HERE if _default else os.path.join(
    HERE, f"f{F_ACT:.2f}" + ("_clean" if STATE_SET == "states_clean" else "") + ("_darkstart" if DARK_START else ""))
os.makedirs(OUT, exist_ok=True)
d = list(STRUCT_DELAY.values())
LIFETIMES = [np.sqrt(d[i] * d[i + 1]) for i in range(4)]  # I1..I4, s
DELAYS = np.logspace(-10, -1, 28) if DARK_START else np.logspace(-9, -1, 25)
# kinetic states of the activated molecules (what the analysis resolves)
KIN_STATES = (["dark*"] if DARK_START else []) + STATES[1:]


def activated(t):
    """(n_kin, T) populations of the activated molecules; columns sum to 1."""
    taus = ([TAU_FORM] if DARK_START else []) + LIFETIMES
    K = lr.linear_K([1 / tau for tau in taus])
    p0 = np.eye(len(taus) + 1)[0]
    return lr.populations(K, p0, np.asarray(t, float))


def populations(t, f=F_ACT):
    """(6, T) fractions of ALL molecules: dark, I1..I5 (the ensemble occupancies)."""
    A = activated(t)
    if DARK_START:
        return np.vstack([(1 - f) + f * A[0], f * A[1:]])
    return np.vstack([np.full(A.shape[1], 1 - f), f * A])


def fmt_t(t):
    return (f"{t * 1e12:.0f} ps" if t < 1e-9 else f"{t * 1e9:.0f} ns" if t < 1e-6
            else f"{t * 1e6:.0f} µs" if t < 1e-3 else f"{t * 1e3:.0f} ms")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = populations(DELAYS)
    np.savetxt(os.path.join(OUT, "populations.csv"),
               np.column_stack([DELAYS, P.T]), delimiter=",",
               header="delay_s," + ",".join(STATES), comments="", fmt="%.6g")
    tf = np.logspace(np.log10(DELAYS[0]) - 0.5, -0.5, 400)
    Af, Ad = activated(tf), activated(DELAYS)
    cols = {"dark*": "#8a8a85", "I1": "#2a78d6", "I2": "#eb6834", "I3": "#1baf7a", "I4": "#eda100", "I5": "#e87ba4"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    for i, s in enumerate(KIN_STATES):
        ax.plot(tf, Af[i], color=cols[s], lw=2)
        ax.plot(DELAYS, Ad[i], "o", color=cols[s], ms=3.5)
        if s in STRUCT_DELAY:
            td = STRUCT_DELAY[s]
            ax.annotate(f"{s} ({PDB[s]})", (td, activated([td])[i, 0]), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=8, color=cols[s])
            ax.axvline(td, color=cols[s], lw=0.8, ls=":", alpha=0.7)
        else:
            ax.annotate("dark", (DELAYS[0], 1.0), xytext=(4, 4), textcoords="offset points", fontsize=8,
                        color=cols[s])
    ax.set_xscale("log")
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("delay (s)", fontsize=9)
    ax.set_ylabel("fraction of activated molecules", fontsize=9)
    ax.set_title("Populations of the activated molecules", fontsize=10, loc="left")
    taus = ([TAU_FORM] if DARK_START else []) + LIFETIMES
    ax.text(0.99, 0.6, "lifetimes:\n" + "\n".join(fmt_t(x) for x in taus), transform=ax.transAxes,
            fontsize=8, color="0.35", va="top", ha="right")
    ax = axes[1]
    bottom = np.zeros(len(DELAYS))
    x = np.arange(len(DELAYS))
    full = {"dark": "#8a8a85", **{k: v for k, v in cols.items() if k != "dark*"}}
    for i, s in enumerate(STATES):
        ax.bar(x, P[i], bottom=bottom, color=full[s], width=0.85, label=f"{s} ({PDB[s]})",
               edgecolor="white", linewidth=0.4)
        bottom += P[i]
    ax.set_xticks(x[::3], [fmt_t(t) for t in DELAYS][::3], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"simulated delay ({len(DELAYS)} ensembles, 3 per decade)", fontsize=9)
    ax.set_ylabel("occupancy in ensemble model", fontsize=9)
    ax.set_title(f"Ensemble occupancies, activation f = {F_ACT}", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "populations.png"), dpi=130)
    print("OUT:", OUT)
    print("lifetimes (s):", [f"{x:.3g}" for x in taus])
