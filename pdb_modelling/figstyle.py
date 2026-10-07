"""Shared style for the TtCarH figures: state colours, time axis, labels."""
import matplotlib.ticker as mticker
import numpy as np

# one colour per state, the same in every figure
COLOR = {"dark": "#8a8a85", "dark*": "#8a8a85", "I1": "#2a78d6", "I2": "#eb6834",
         "I3": "#1baf7a", "I4": "#c98500", "I5": "#d55181"}
INK, INK2, GRID = "#222222", "#5f5f5a", "#ececea"


def fmt_time(t, digits=3):
    """Seconds -> '548 µs', '5.48 ms', '100 ps'."""
    for scale, unit in ((1e-12, "ps"), (1e-9, "ns"), (1e-6, "µs"), (1e-3, "ms"), (1.0, "s")):
        if t < scale * 1000 * (1 - 1e-6) or unit == "s":
            v = float(f"{t / scale:.{digits}g}")     # round to significant digits ...
            return f"{v:g} {unit}"                   # ... and print without exponent
    return f"{t:g} s"


def time_axis(ax, which="x"):
    """Log time axis labelled in ps/ns/µs/ms at each decade."""
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_locator(mticker.LogLocator(base=10, numticks=20))
    axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: fmt_time(v, 3)))
    axis.set_minor_formatter(mticker.NullFormatter())


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9a9a95")
    ax.tick_params(labelsize=8, colors=INK2)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def title(ax, main, sub=None):
    ax.set_title(main, fontsize=10.5, loc="left", color=INK, pad=18 if sub else 6)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")


def peak_labels(ax, t, P, names, labels, ymax=1.0):
    """Label each curve just above its maximum."""
    for i, n in enumerate(names):
        j = int(np.argmax(P[i]))
        at_edge = j < 0.03 * len(t)          # peak at the left edge (e.g. dark at t -> 0)
        ax.annotate(labels[i], (t[j], P[i, j]), xytext=(10, 2) if at_edge else (0, 6),
                    textcoords="offset points", ha="left" if at_edge else "center", va="bottom",
                    fontsize=8.5, color=COLOR[n], fontweight="bold")
