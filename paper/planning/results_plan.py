"""Results plan as a one-page figure (guide for writing; not a paper figure)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, INK2, RED, GREEN = "#1d1d1b", "#5f5f5a", "#c0392b", "#1b7a4f"
FILL = {"0": "#eef3fb", "1": "#fdf1e8", "2": "#eaf6f0"}
fig = plt.figure(figsize=(16.5, 11.7))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

def box(x, y, w, h, part, title, lines, fig_note, todo=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=FILL[part], ec="#b9b9b3", lw=1))
    ax.text(x + 1, y + h - 1.6, title, fontsize=11.5, weight="bold", color=INK, va="top")
    ty = y + h - 5.2
    for ln in lines:
        col = RED if ln.startswith("!") else INK
        ax.text(x + 1.4, ty, ("• " + ln.lstrip("!")), fontsize=8.6, color=col, va="top")
        ty -= 2.35 + 1.75 * ln.count("\n")
    ty -= 0.6
    ax.text(x + 1.4, ty, "Figure: " + fig_note, fontsize=8.3, color=GREEN, style="italic", va="top")
    if todo:
        ax.text(x + 1.4, ty - 2.2, "To do: " + todo, fontsize=8.3, color=RED, va="top")


def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#8a8a85", lw=1.4))

ax.text(1.5, 97.6, "Results plan", fontsize=17, weight="bold", color=INK)
ax.text(1.5, 95.0, "TtCarH, sequential dark → I1–I5. Numbers checked against ra_inputs_check, ra_fofo_alpha, ra_quality_grid, ra_beamtime "
        "(10 replicates; 'n/10' = runs with all five lifetimes within 10 %).  Red = correction to the earlier plan or open item.",
        fontsize=9, color=INK2)

# Part 0
box(1.5, 78.2, 97, 14.3, "0", "Part 0 — The model: is the assumed TtCarH kinetics realistic?",
    ["Sequential five-step model (I1 formation 1 ns; later lifetimes 54.8 ns, 5.48 µs, 548 µs, 5.48 ms) compared with TtCarH transient-absorption kinetics.",
     "!No TtCarH TA data in the repository: source needed (published values to quote/digitise, or own measurements)."],
    "TA kinetics vs model populations (or a table of lifetimes).", "find TA data; decide figure vs table")
arrow(50, 77.6, 50, 76.2)

# Part 1
box(1.5, 39.5, 47.5, 36, "1", "Part 1a — Error-free: does every input work?",
    ["Fixed: b = 30 %, 28 delays, 1.0–3.0 Å.",
     "Lifetimes correct for every input at every resolution (worst 1.3–5.7 %): they come from the global fit.",
     "Failures show in the mechanism (population error):",
     "  ΔI picks the wrong scheme at 1.0–2.0 Å (pop. error 0.91), right at 2.5–3.0 Å.",
     "!  ΔF also picks the wrong scheme at 1.0 Å: the trap is 'absolute\n   amplitudes/intensities as the floor reference', not intensities only.",
     "Xtrapol8 traps (1.5 Å), each with a fix:",
     "  per-delay outlier rejection: worst lifetime 12 % → 0.9 % with a common set.",
     "  per-delay occupancy for F_extr: pop. error 0.66–0.95 → 0.01–0.02 with one common b.",
     "!  per-delay rescale of F_extr: no 'before' run, so it is a method step, not a result.",
     "Fo–Fo maps behave as occupancy ≈ b/2 (Eq. half)."],
    "per input: worst lifetime error, population error, map CC; Xtrapol8 before/after.",
    "rescale trap: run without it, or describe as a step")
box(51, 39.5, 47.5, 36, "1", "Part 1b — Realistic errors: which input to use?",
    ["Donor error model, 10 replicates per resolution; six inputs.",
     "Unweighted fail: Fo–Fo at 1.0 Å (0/10) and 3.0 Å (1/10); ΔI everywhere (0–4/10).",
     "Unweighted Fo–Fo is acceptable at 1.5–2.0 Å (9–10/10).",
     "qFo–Fo: 10/10 at 1.0–2.5 Å.",
     "!Weighted inputs do NOT work at every resolution: at 3.0 Å qFo–Fo 4/10,\n   ΔF/σ 6/10, ΔI/σ 7/10.",
     "Recommendation: qFo–Fo — best overall, and the weighting Xtrapol8 already\n   uses, so the pipeline runs with standard tools; note the 3.0 Å exception.",
     "!1.0 Å is worse than 1.5 Å here and in every Part 2 grid: explain\n   (donor data quality at 1.0 Å?) before writing."],
    "6 inputs × 5 resolutions, worst lifetime error (replicates) and n/10.",
    "explain the 1.0 Å result")
arrow(50, 38.9, 50, 36.6)

# Part 2
w = 23.4
box(1.5, 2, w, 34, "2", "2a — Resolution × occupancy",
    ["qFo–Fo, 28 delays, ν = 1.",
     "Lowest b with ≥ 8/10:",
     "  1.0 Å 20 %", "  1.5 Å 10 %", "  2.0 Å 15 %", "  2.5 Å 30 % (20 %: 7/10)",
     "!  3.0 Å 50 % (30 %: 5/10)",
     "!Plan said 10–15 % at 1.0–2.0 Å,\n   30 % at 3.0 Å: correct this.",
     "Cap at 50 %: amplitude differences\n   stop being linear (Eq. half)."],
    "heatmap b × d, n/10.")
box(1.5 + w + 1, 2, w, 34, "2", "2b — Resolution × delays",
    ["qFo–Fo, b = 30 %, ν = 1, 6–40 delays.",
     "Fewest delays with ≥ 8/10:",
     "  1.0 Å 14–20", "  1.5 Å 8", "  2.0 Å 14", "  2.5 Å 28", "  3.0 Å 40 (8/10)",
     "Agrees with the plan: ~14–20 at high\n   resolution, 28–40 at 2.5–3.0 Å."],
    "heatmap delays × d, n/10.")
box(1.5 + 2 * (w + 1), 2, w, 34, "2", "2c — Fixed beamtime",
    ["!Already run (280 points × 10), not 'to run'.",
     "Budget N_p = 4–256 × delays 8–80 × d.",
     "Budget for ≥ 8/10 at 20–40 delays:",
     "  1.5 Å ~8", "  1.0 Å ~16", "  2.0 Å ~32", "  2.5 Å ~64", "  3.0 Å ~128",
     "Few delays (8–10) rarely help; 20–40 is\n   robust; 60–80 costs little at large N_p."],
    "per d: n/10 over N_p × delays; budget needed vs d.")
box(1.5 + 3 * (w + 1), 2, w, 34, "2", "2d — Data quality: one rule",
    ["Noise ν = 0.5–8 × d, and b × ν at 2.0 Å.",
     "Largest ν with ≥ 8/10: 1.0 Å 1;\n   1.5 Å 3; 2.0 Å 2; 2.5 Å 1; 3.0 Å 0.5.",
     "All grids collapse on R_iso(signal) /\n   R_iso(noise):",
     "  < 0.3: none pass", "  0.5–1: ~60 % of runs pass", "  > 1: ~86 % pass",
     "Total χ collapses less well (1.0 Å,\n   low b: high χ, still fails) → SI.",
     "Take-home: aim for R_iso ratio ≳ 1."],
    "b × ν heatmap + error vs R_iso ratio.")
fig.savefig("paper/planning/results_plan.pdf"); fig.savefig("paper/planning/results_plan.png", dpi=110)
