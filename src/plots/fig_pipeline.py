"""Pipeline figure for Teach, Then Keep (Dec 7). Same fonts/palette as src/plots/figures.py.
  /data/szp6118/conda-envs/cbd/bin/python src/plots/fig_pipeline.py   -> acl2/figure/fig0_pipeline.{pdf,png}"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "plots"))
import figures as F  # noqa: E402
from figures import plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Circle  # noqa: E402

F.FIG = ROOT / "acl2" / "figure"
INK, MUTED, LINE = "#1d1d1f", "#6b6b70", "#9a9a9a"
FILL, FILL2 = "#f4f4f4", "#fbeee6"
STRAT = [("Direct", "#bdbdbd"), ("Brute force", F.ORANGE), ("Coordinates", F.BLUE), ("Casework", F.GREEN)]

fig = plt.figure(figsize=(F.FULL_W, 2.75))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 44)
ax.axis("off")


def box(x, y, w, h, title, body=None, fc=FILL, ec=LINE, bold=True, fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=0.6))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal")
    if body:
        ax.text(x + w / 2, y + h - 5.0, body, ha="center", va="top", fontsize=5.7, color=MUTED, linespacing=1.25)


def arrow(x0, y0, x1, y1, text=None, color=INK, conn="arc3", dy=1.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.7, mutation_scale=6, shrinkA=0, shrinkB=0,
                                connectionstyle=conn))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=5.5, color=MUTED)


def chips(x, y, labels=True, size=1.1, gap=0.9):
    for k, (n, c) in enumerate(STRAT):
        ax.add_patch(FancyBboxPatch((x + k * (size * 2 + gap), y), size * 2, size, boxstyle="round,pad=0,rounding_size=0.3",
                                    fc=c, ec="none"))


# ------------------------------------------------------------------ stage labels
ax.text(0.6, 42.6, "Step 1  Teach: multi-strategy fine-tuning", fontsize=7.2, fontweight="bold", color=INK, va="top")
ax.text(0.6, 21.0, "Step 2  Keep: RL under hints with a hint-blind novelty reward", fontsize=7.2, fontweight="bold",
        color=INK, va="top")
ax.plot([0.6, 99.4], [22.6, 22.6], color="#dddddd", lw=0.6)

# ------------------------------------------------------------------ step 1
y1, h1 = 25.5, 13.5
box(0.6, y1, 15, h1, "MATH problem", "5,586 training\nproblems, levels 3-5")
box(19.5, y1, 22, h1, "Qwen3.5-27B writes", "2 solutions per strategy hint\n(or NOT_APPLICABLE)")
for k, (n, c) in enumerate(STRAT):
    xx = 20.8 + k * 5.15
    ax.add_patch(FancyBboxPatch((xx, y1 + 1.4), 4.6, 2.1, boxstyle="round,pad=0,rounding_size=0.5", fc=c, ec="none"))
    ax.text(xx + 2.3, y1 + 2.45, {"Coordinates": "Coords"}.get(n, n.split()[0]), ha="center", va="center", fontsize=4.9,
            color="white" if n in ("Coordinates", "Casework") else INK)
box(45.5, y1, 24, h1, "Filter", "keep a solution only if it is correct\nAND the hint-blind judge confirms\nthe requested strategy")
ax.text(57.5, y1 + 1.6, "44,688 $\\rightarrow$ 19,173 kept", ha="center", va="bottom", fontsize=5.7, color=INK)
box(73.5, y1, 25.9, h1, "SFT  Qwen2.5-Math-1.5B", "10,989 examples with the hint\n+ 4,987 without a hint\n(model picks a strategy itself)",
    fc=FILL2, ec=F.VERMILION)
for xa, xb in ((15.6, 19.5), (41.5, 45.5), (69.5, 73.5)):
    arrow(xa, y1 + h1 / 2, xb, y1 + h1 / 2)

# ------------------------------------------------------------------ step 2
y2, h2 = 3.0, 15.0
box(0.6, y2, 15, h2, "Problem $x$ + hint $h_i$", "each of the 4 hints,\n4 rollouts each:\none group of $G{=}16$")
# policy box with a 4x4 grid of rollouts coloured by judged strategy (x = wrong)
box(19.5, y2, 22, h2, "Policy $\\pi_\\theta$, initialised from SFT", None, fc=FILL2, ec=F.VERMILION, fs=6.2)
grid = [[0, 0, 1, 9], [2, 2, 0, 2], [3, 9, 3, 3], [1, 1, 9, 0]]  # row = hint, value = strategy (9 = wrong)
for r, row in enumerate(grid):
    ax.text(21.3, y2 + 10.4 - r * 2.6, f"$h_{r + 1}$", fontsize=5.6, color=MUTED, va="center", ha="center")
    for c, s in enumerate(row):
        cx, cy = 25.0 + c * 3.6, y2 + 10.4 - r * 2.6
        if s == 9:
            ax.text(cx, cy, "$\\times$", ha="center", va="center", fontsize=7, color="#b33")
        else:
            ax.add_patch(Circle((cx, cy), 1.05, fc=STRAT[s][1], ec="white", lw=0.4))
box(45.5, y2, 24, h2, "Label each rollout", "verifier: correct $c(a) \\in \\{0,1\\}$\n\nhint-blind judge: masks the hint's\nwords, labels the method that\nproduces the answer")
box(73.5, y2, 25.9, h2, "Reward + Dr. GRPO update",
    "$r(a) = c(a)\\,(1 + \\lambda\\,\\nu(a))$,  $\\lambda = 2$\n\n$\\nu(a)$ = share of correct rollouts under\nthe OTHER hints whose strategy differs")
for xa, xb in ((15.6, 19.5), (41.5, 45.5), (69.5, 73.5)):
    arrow(xa, y2 + h2 / 2, xb, y2 + h2 / 2)
# update loops back to the policy, below the boxes
ax.plot([86.4, 86.4, 30.5], [y2, 1.0, 1.0], color=INK, lw=0.7, solid_capstyle="butt")
arrow(30.5, 1.0, 30.5, y2)
ax.text(58.5, 1.4, "update $\\pi_\\theta$, repeat for 200 steps", fontsize=5.5, color=MUTED, ha="center", va="bottom")
ax.text(30.5, y2 + 0.5, "$\\times$ = incorrect", fontsize=5.0, color=MUTED, ha="center", va="bottom")
# legend for strategy colours
lx = 2.0
for k, (n, c) in enumerate(STRAT):
    pass
F.save(fig, "fig0_pipeline")
