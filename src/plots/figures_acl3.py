"""Figures for the rewritten paper (acl3/, Dec 16). Same fonts and sizes as figures.py, new content and wording.
  /data/szp6118/conda-envs/cbd/bin/python src/plots/figures_acl3.py          -> acl3/figure/*.{pdf,png}
Wording: 'differ' is called 'strategy diversity' and 'cross - same' is called 'hint separation' in this version.

fig1_example   (column)  one MATH-500 problem, two solutions, and the strategies of 16 real samples per model
fig2_method    (full)    Teach (data + fine-tuning) and Keep (rollouts under hints, worked rewards)
fig3_narrows   (column)  RL minus base distinct strategies for the 12 released pairs
fig4_results   (full)    (a) accuracy vs diversity with the interpolation curve; (b) strategy mix
fig5_gaming    (column)  hint separation seen by the ordinary and the hint-blind judge (runs from the base model)
fig6_solve     (column)  pass@k, ours minus SFT->GRPO, on MATH-500 and on Beyond Accuracy
figA_*                   appendix: where RL narrows, diversity over training, forced openings, training curves"""
import collections
import glob
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "plots"))
sys.path.insert(0, str(ROOT / "src"))
import figures as F  # noqa: E402
import figures_idea1 as I  # noqa: E402
from common import ILL_POSED  # noqa: E402
from figures import plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

F.FIG = ROOT / "acl3" / "figure"
EV = ROOT / "out/idea1/eval"
SK = Path("/scratch/sjl6932/Multitudes/out/keepdiv/eval")  # Seungkyu's UL and OB runs
INK, MUTED, LINE = "#1d1d1f", "#5f5f66", "#a6a6a6"
STRAT = {"direct_computation": ("Direct computation", "#c9c9c9"), "brute_force": ("Brute force", F.ORANGE),
         "casework_enumeration": ("Casework", F.GREEN), "coordinate_geometry": ("Coordinates", F.BLUE),
         "other": ("Other 17 types", "#7d7d7d")}
TYPES = {t["id"] for t in json.load(open(ROOT / "data/types/types.json"))["types"]}
plt.rcParams.update({"axes.grid": False})


def load(m, mode="plain"):
    p = (SK if m in ("UL", "OB") else EV) / f"{m}_text_{mode}.blind.jsonl"
    return sorted((json.loads(x) for x in open(p)), key=lambda r: r["pid"])


def acc_div(rows):
    ok = n = diff = pairs = 0
    for r in rows:
        ok, n = ok + sum(r["correct"]), n + len(r["correct"])
        c = collections.Counter(t for g, t in zip(r["correct"], r["type"]) if g and t in TYPES)
        k = sum(c.values())
        pairs += k * (k - 1) / 2
        diff += k * (k - 1) / 2 - sum(v * (v - 1) / 2 for v in c.values())
    return ok / n, diff / pairs


def canvas(w, h):
    """An axis in centimetres, so boxes and text can be placed by hand."""
    fig = plt.figure(figsize=(w * F.CM, h * F.CM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fc="#f5f5f5", ec=LINE, lw=0.5, r=0.08):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def dump(fig, name):
    F.FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(F.FIG / f"{name}.{ext}", bbox_inches=None)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- Fig 1
def fig1(pid=187):
    fig, ax = canvas(7.7, 5.98)
    top = 5.96
    box(ax, 0.02, top - 0.86, 7.66, 0.84, fc="#f2f2f2", ec="none")
    ax.text(0.15, top - 0.14, "Hillary has eleven coins, all dimes and nickels. In total, the coins are\n"
            "worth 75 cents. How many nickels does she have?", fontsize=7.2, va="top", color=INK, linespacing=1.3)
    y, h = top - 2.94, 1.94
    for x, key, lines in (
            (0.02, "direct_computation", ["$d + n = 11$", "$10d + 5n = 75$", "Subtract: $d = 4$, so $n = 7$."]),
            (3.92, "brute_force", ["$d{=}0$: 55¢   $d{=}1$: 60¢   $d{=}2$: 65¢", "$d{=}3$: 70¢   $d{=}4$: 75¢  $\\checkmark$",
                                   "So $d = 4$ and $n = 7$."])):
        box(ax, x, y, 3.76, h, fc="white")
        ax.add_patch(Rectangle((x + 0.13, y + h - 0.42), 0.24, 0.24, fc=STRAT[key][1], ec="none"))
        ax.text(x + 0.47, y + h - 0.30, STRAT[key][0], fontsize=7.4, fontweight="bold", va="center", color=INK)
        for i, s in enumerate(lines):
            ax.text(x + 0.13, y + h - 0.80 - 0.43 * i, s, fontsize=6.9, va="center", color=INK)
    ax.text(0.02, y - 0.30, "Strategies of 16 sampled answers", fontsize=7.4, fontweight="bold", va="center", color=INK)
    rows = [("grpo", "GRPO from base"), ("sft", "SFT (teach)"), ("A", f"SFT {I.ARROW} GRPO"), ("B", f"SFT {I.ARROW} ours (keep)")]
    order = ["direct_computation", "brute_force", "casework_enumeration", "coordinate_geometry", None]
    s, gap = 0.27, 0.058
    for i, (m, name) in enumerate(rows):
        r = load(m)[pid]
        lab = sorted((t if c else None for c, t in zip(r["correct"], r["type"])), key=order.index)
        yy = y - 0.83 - i * 0.43
        ax.text(0.02, yy + s / 2, name, fontsize=7.2, va="center", color=INK, fontweight="bold" if m == "B" else "normal")
        for j, t in enumerate(lab):
            xx = 2.42 + j * (s + gap)
            if t is None:
                ax.add_patch(Rectangle((xx + 0.01, yy + 0.01), s - 0.02, s - 0.02, fc="white", ec=LINE, lw=0.5))
                ax.text(xx + s / 2, yy + s / 2 - 0.005, "×", fontsize=6.5, ha="center", va="center", color=MUTED)
            else:
                ax.add_patch(Rectangle((xx, yy), s, s, fc=STRAT[t][1], ec="none"))
    yy, x = y - 2.62, 0.02
    for key, w in (("direct_computation", 1.66), ("brute_force", 1.48), ("casework_enumeration", 1.34),
                   ("coordinate_geometry", 1.58)):
        ax.add_patch(Rectangle((x, yy), 0.2, 0.2, fc=STRAT[key][1], ec="none"))
        ax.text(x + 0.27, yy + 0.095, {"direct_computation": "Direct comp."}.get(key, STRAT[key][0]), fontsize=6.4,
                va="center", color=INK)
        x += w
    ax.add_patch(Rectangle((x + 0.01, yy + 0.01), 0.18, 0.18, fc="white", ec=LINE, lw=0.5))
    ax.text(x + 0.1, yy + 0.09, "×", fontsize=5, ha="center", va="center", color=MUTED)
    ax.text(x + 0.27, yy + 0.095, "Wrong", fontsize=6.4, va="center", color=INK)
    dump(fig, "fig1_example")


# ---------------------------------------------------------------- Fig 2
def fig2():
    W, H = 16.0, 5.25
    fig, ax = canvas(W, H)
    D, B, C, K = "direct_computation", "brute_force", "coordinate_geometry", "casework_enumeration"
    ax.text(0.02, H - 0.2, "Step 1: Teach", fontsize=8.6, fontweight="bold", va="center", color=INK)
    ax.text(5.35, H - 0.2, "Step 2: Keep", fontsize=8.6, fontweight="bold", va="center", color=INK)
    ax.plot([5.08, 5.08], [0.05, H - 0.02], color="#d0d0d0", lw=0.6)

    def arrow(x0, y0, x1, y1, **kw):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7,
                                                                      mutation_scale=7, shrinkA=0, shrinkB=0, **kw))

    # ---- step 1: three boxes, top to bottom
    ys, h, w = (3.42, 1.87, 0.12), 1.28, 4.75
    txt = [("A larger model writes solutions", "two per problem for each of four strategies\n(44,688 solutions)"),
           ("Keep only what passes two checks", "the answer is correct, and a judge confirms\nthe strategy (19,173 solutions)"),
           ("Fine-tune the small model (SFT)", "prompts with the strategy's hint, and\nprompts with no hint (15,976 examples)")]
    for yy, (a, b) in zip(ys, txt):
        last = yy == ys[-1]
        box(ax, 0.02, yy, w, h, fc="#fbeee6" if last else "#f5f5f5", ec=F.VERMILION if last else LINE)
        ax.text(0.02 + w / 2, yy + h - 0.24, a, ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK)
        ax.text(0.02 + w / 2, yy + h - 0.82, b, ha="center", va="center", fontsize=6.8, color=MUTED, linespacing=1.25)
    for a, b in zip(ys, ys[1:]):
        arrow(0.02 + w / 2, a, 0.02 + w / 2, b + h)

    # ---- step 2: rollouts under four hints -> strategy labels -> rewards
    grid = [(D, "Compute with standard formulas.", [D, D, D, None]), (B, "List or check all cases.", [B, D, B, B]),
            (C, "Use coordinates.", [C, C, None, D]), (K, "Split into disjoint cases.", [K, D, K, None])]
    x0, xg, xr, dy, ytop = 5.35, 9.28, 12.82, 0.62, 3.35
    ax.text(x0, 4.28, "Same problem, four hints", fontsize=7.2, fontweight="bold", color=INK, va="center")
    ax.text(xg - 0.2, 4.28, "Four answers per hint", fontsize=7.2, fontweight="bold", color=INK, va="center")
    ax.text(xr - 0.25, 4.28, "Reward $c\\,(1 + \\lambda\\nu)$", fontsize=7.2, fontweight="bold", color=INK, va="center")
    correct = [(i, t) for i, (_, _, row) in enumerate(grid) for t in row if t]
    for i, (key, hint, row) in enumerate(grid):
        yy = ytop - i * dy
        box(ax, x0, yy - 0.06, 3.5, 0.5, fc="white", r=0.06)
        ax.text(x0 + 0.12, yy + 0.18, hint, fontsize=6.9, va="center", color=INK)
        arrow(x0 + 3.5, yy + 0.19, xg - 0.06, yy + 0.19)
        for j, t in enumerate(row):
            xx = xg + j * 0.52
            if t is None:
                ax.add_patch(Rectangle((xx + 0.01, yy + 0.01), 0.36, 0.36, fc="white", ec=LINE, lw=0.5))
                ax.text(xx + 0.19, yy + 0.185, "×", fontsize=8, ha="center", va="center", color=MUTED)
            else:
                ax.add_patch(Rectangle((xx, yy), 0.38, 0.38, fc=STRAT[t][1], ec="none"))
            others = [u for k, u in correct if k != i]
            r = 0.0 if t is None else 1 + 2 * np.mean([u != t for u in others])
            ax.text(xr + j * 0.78, yy + 0.19, "0" if t is None else f"{r:.1f}", fontsize=7.4, ha="center", va="center",
                    color=MUTED if t is None else INK, fontweight="bold" if r >= 2.5 else "normal")
    arrow(xg + 4 * 0.52 + 0.02, ytop - 1.5 * dy + 0.19, xr - 0.36, ytop - 1.5 * dy + 0.19)
    ax.text(xg - 0.2, 3.97, "color = judged strategy", fontsize=6.4, color=MUTED, va="center")
    ax.text(xr - 0.25, 3.97, "high if rare under the other hints", fontsize=6.4, color=MUTED, va="center")
    ax.text(xg + 0.97, 1.16, "labels come from a judge that\ndoes not see the hint's wording", fontsize=6.4, color=MUTED,
            ha="center", va="center", linespacing=1.2)
    # GRPO update, back to the policy
    box(ax, x0, 0.12, 10.6, 0.62, fc="#fbeee6", ec=F.VERMILION)
    ax.text(x0 + 5.3, 0.43, "Dr. GRPO updates the policy on all 16 answers together; start from SFT, repeat for 200 steps",
            fontsize=7.2, ha="center", va="center", color=INK)
    arrow(xr + 1.17, ytop - 3 * dy - 0.12, xr + 1.17, 0.74)
    arrow(x0 + 1.75, 0.74, x0 + 1.75, ytop - 3 * dy - 0.06)
    dump(fig, "fig2_method")


# ---------------------------------------------------------------- Fig 3
def fig3():
    rows = [(r[0], *F.est_ci(r[3]), int(r[4])) for r in F.md_rows(F.OUT / "results_128.md", "Pair (RL recipe)")]
    rows = sorted(rows, key=lambda r: (r[4] < 40, r[1]))
    fig, ax = plt.subplots(figsize=(F.COL_W, 2.35))
    pos = [k + (0.7 if r[4] < 40 else 0) for k, r in enumerate(rows)]
    for y, (name, est, lo, hi, n) in zip(pos, rows):
        sig = hi < 0 or lo > 0
        F.dot(ax, est, y, lo, hi, F.BLUE if sig else F.GREY, filled=sig)
        ax.text(1.0, y, f"{n}", transform=ax.get_yaxis_transform(), va="center", ha="right", fontsize=6.5, color=MUTED)
    ax.text(1.0, -1, "problems", transform=ax.get_yaxis_transform(), va="center", ha="right", fontsize=6.5, color=MUTED)
    ax.axvline(0, color=F.GREY, lw=0.6, zorder=1)
    ax.axhline(5.85, color="#d0d0d0", lw=0.6, ls=(0, (3, 2)))
    lab = [r[0].replace(" (SimpleRL-Zoo)", "").replace("(Oat-Zero)", "(OZ)") for r in rows]
    ax.set_yticks(pos, lab)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(pos[-1] + 0.5, -1.5)
    ax.set_xlim(-0.85, 0.8)
    ax.xaxis.set_major_locator(F.MultipleLocator(0.4))
    ax.set_xlabel("Change in strategies per problem (RL $-$ base)")
    F.save(fig, "fig3_narrows", F.COL_W)


# ---------------------------------------------------------------- Fig 4
def fig4():
    fig, (a, b) = plt.subplots(1, 2, figsize=(F.FULL_W, 2.45), gridspec_kw=dict(width_ratios=[1.12, 1], wspace=0.5))
    P = {m: acc_div(load(m)) for m in ("grpo", "sft", "A", "B", "C", "E1", "UL", "OB", "mix25", "mix50", "mix75")}
    curve = [P[m] for m in ("sft", "mix25", "mix50", "mix75", "A")]
    a.plot(*zip(*curve), color=F.GREY, lw=0.9, ls=(0, (4, 2)), marker="o", ms=2.4, mfc="white", mec=F.GREY, mew=0.7, zorder=1)
    a.text(0.572, 0.195, "Weight\ninterpolation", fontsize=6.8, color=MUTED, ha="right", va="center", linespacing=1.15)
    dark = "#3c3c43"
    lab = {"sft": ("SFT", (6, 1), "left"), "grpo": ("GRPO from base", (-6, -6), "right"), "A": (f"SFT{I.ARROW}GRPO", (4, -8), "center"),
           "E1": ("KL penalty", (6, 1), "left"), "UL": ("Unlikeliness", (5, 5), "left"), "OB": ("Outcome-based", (6, 0), "left"),
           "C": ("Hints only", (6, 1), "left"), "B": ("Ours", (7, 1), "left")}
    for m, (name, off, ha) in lab.items():
        ours = m == "B"
        a.plot(*P[m], "o" if m != "C" else "s", color=F.VERMILION if ours else F.ORANGE if m == "C" else dark, ms=6 if ours else 4.2,
               mec="white", mew=0.5, zorder=4)
        a.annotate(name, P[m], xytext=off, textcoords="offset points", fontsize=8 if ours else 6.8, ha=ha, va="center",
                   color=INK, fontweight="bold" if ours else "normal")
    for m, c, k in (("A2", dark, "o"), ("C2", F.ORANGE, "s")):  # second runs
        a.plot(*acc_div(load(m)), k, mfc="white", mec=c, ms=3.8, mew=0.9, zorder=3)
    a.set_xlim(0.50, 0.785)
    a.set_ylim(0.02, 0.345)
    a.set_xticks([0.5, 0.55, 0.6, 0.65, 0.7, 0.75])
    a.xaxis.set_major_formatter(F.PercentFormatter(1.0, decimals=0))
    a.set_xlabel("Accuracy on MATH-500")
    a.set_ylabel("Strategy diversity")
    F.letter(a, "a", x=-0.15, y=1.0)

    order = [("grpo", "GRPO from base"), ("sft", "SFT"), ("A", f"SFT{I.ARROW}GRPO"), ("E1", "KL penalty"), ("UL", "Unlikeliness"),
             ("OB", "Outcome-based"), ("C", "Hints only"), ("B", "Ours")]
    y = np.arange(len(order))[::-1]
    groups = ["brute_force", "casework_enumeration", "coordinate_geometry", "other"]
    for yi, (m, name) in zip(y, order):
        c = collections.Counter(t if t in STRAT else "other" for r in load(m) for ok, t in zip(r["correct"], r["type"])
                                if ok and t in TYPES)
        n, left = sum(c.values()), 0
        for g in groups:
            v = c[g] / n
            b.barh(yi, v, left=left, height=0.64, color=STRAT[g][1], lw=0.6, edgecolor="white")
            if v >= 0.037:
                b.text(left + v / 2, yi, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.2,
                       color=F.BLACK if g == "brute_force" else "white")
            left += v
    b.set_yticks(y, [n for _, n in order])
    b.get_yticklabels()[-1].set_fontweight("bold")
    b.tick_params(axis="y", length=0)
    b.set_xlim(0, 0.42)
    b.xaxis.set_major_formatter(F.PercentFormatter(1.0, decimals=0))
    b.set_xlabel("Correct answers that are not direct computation")
    b.legend([plt.Rectangle((0, 0), 1, 1, color=STRAT[g][1]) for g in groups], [STRAT[g][0] for g in groups], ncol=4,
             loc="lower center", bbox_to_anchor=(0.36, 0.985), fontsize=6.4, handlelength=0.9, columnspacing=0.8)
    F.letter(b, "b", x=-0.36, y=1.0)
    F.save(fig, "fig4_results")


# ---------------------------------------------------------------- Fig 5
def fig5():
    rows = F.md_rows(F.OUT / "stage2" / "ckpt_eval_blind.md", "run", section="## With hints")
    v = {(r[0], r[1]): F.est_ci(r[6]) for r in rows}
    runs = [("(i) plain GRPO", "GRPO"), ("(iv) full method, λ 2", "Novelty reward,\nordinary judge"),
            ("(iv) full method, λ 2, hint-blind judge", "Novelty reward,\nhint-blind judge")]
    fig, ax = plt.subplots(figsize=(F.COL_W, 1.65))
    w = 0.34
    for off, (j, _, name, _), col in zip((-w / 2 - 0.01, w / 2 + 0.01), F.JUDGES, ("#9a9aa0", F.VERMILION)):
        for x, (run, _) in enumerate(runs):
            e, lo, hi = v[(run, j)]
            ax.bar(x + off, e, width=w, color=col, lw=0, label=f"Measured by the {name.lower()}" if x == 0 else None)
            ax.errorbar(x + off, e, yerr=[[e - lo], [hi - e]], fmt="none", ecolor=F.BLACK, elinewidth=0.6)
            ax.text(x + off, max(hi, 0) + 0.01, f"{abs(round(e, 2)):.2f}", ha="center", va="bottom", fontsize=6.8)
    ax.axhline(0, color=F.BLACK, lw=0.6)
    ax.set_xticks(range(3), [n for _, n in runs])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-0.005, 0.43)
    ax.yaxis.set_major_locator(F.MultipleLocator(0.1))
    ax.set_ylabel("Hint separation")
    ax.set_xlabel("Trained with")
    ax.legend(loc="lower center", bbox_to_anchor=(0.44, 1.0), ncol=2, fontsize=6.6, handlelength=0.9)
    F.save(fig, "fig5_gaming", F.COL_W)


# ---------------------------------------------------------------- Fig 6
def passk_math(m, ks):
    sys.path.insert(0, str(ROOT / "src" / "ttk"))
    from passk import load as ld, pass_at
    d = ld(m)
    return np.array([[pass_at(len(d[p]), sum(d[p]), k) for k in ks] for p in sorted(d)]) * 100


def passk_ba(m, ks):
    d = collections.defaultdict(list)
    for x in open(ROOT / f"out/ba_ours/gen/ttk-{m}.jsonl"):
        r = json.loads(x)
        if r["problem_id"] not in ILL_POSED:
            d[r["problem_id"]].append(bool(r["correct"]))
    return np.array([[1 - comb(len(d[p]) - sum(d[p]), k) / comb(len(d[p]), k) for k in ks] for p in sorted(d)]) * 100


def fig6():
    fig, axs = plt.subplots(1, 2, figsize=(F.COL_W, 1.65), gridspec_kw=dict(wspace=0.42))
    for ax, fn, ks, title, let in ((axs[0], passk_math, [2 ** i for i in range(9)], "MATH-500", "a"),
                                   (axs[1], passk_ba, [2 ** i for i in range(8)], "Beyond Accuracy", "b")):
        d = fn("B", ks) - fn("A", ks)
        idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
        s = d[idx].mean(1)
        lo, hi = np.percentile(s, 2.5, 0), np.percentile(s, 97.5, 0)
        print(title, len(d), [f"{k}: {m:+.1f} [{a:+.1f},{b:+.1f}]" for k, m, a, b in zip(ks, d.mean(0), lo, hi)])
        ax.axhline(0, color=F.BLACK, lw=0.7)
        ax.fill_between(ks, lo, hi, color=F.VERMILION, alpha=0.18, lw=0)
        ax.plot(ks, d.mean(0), color=F.VERMILION, marker="o", ms=3, lw=1.2, mec="white", mew=0.4)
        ax.set_xscale("log", base=2)
        ax.minorticks_off()
        ax.set_xticks([1, 4, 16, 64, 256][: 5 if ks[-1] > 128 else 4], ["1", "4", "16", "64", "256"][: 5 if ks[-1] > 128 else 4])
        ax.set_title(title, fontsize=7.4, pad=4)
        ax.set_xlabel("Samples $k$")
    axs[0].set_ylabel("Pass@$k$, ours $-$ SFT→GRPO\n(points)")
    axs[0].set_ylim(-5, 2)
    axs[1].set_ylim(-12, 4.8)
    axs[1].yaxis.set_major_locator(F.MultipleLocator(4))
    F.save(fig, "fig6_solve", F.COL_W)


# ---------------------------------------------------------------- appendix: redraw with the new wording
WORDS = [("Strategy diversity (differ)", "Strategy diversity"), (r"$\Delta$ differ vs. GRPO (step 200)", "Diversity minus GRPO (step 200)"),
         ("Differ", "Strategy diversity"), ("differ", "strategy diversity")]


def reworded(fn, old, new):
    save0 = F.save

    def save(fig, name, width=F.FULL_W):
        for ax in fig.axes:
            for get, put in ((ax.get_ylabel, ax.set_ylabel), (ax.get_xlabel, ax.set_xlabel)):
                s = get()
                for x, y in WORDS:
                    if x in s:
                        put(s.replace(x, y))
                        break
            for t in ax.texts:
                if "go threshold" in t.get_text():
                    t.set_text("half keep the strategy")
        save0(fig, new, width)

    F.save = save
    try:
        fn()
    finally:
        F.save = save0


def figA_over_training():
    rows = F.md_rows(F.OUT / "stage2" / "ckpt_eval.md", "step", section="## plain")
    base = next(float(r[5]) for r in rows if r[0] == "0")
    fig, ax = plt.subplots(figsize=(F.COL_W, 2.0))
    for k in list(F.RUNS)[::-1]:
        v = [(0, base)] + [(int(r[0]), float(r[5])) for r in rows if r[1] == k]
        grpo = k == list(F.RUNS)[0]
        ax.plot(*zip(*v), color=F.RUNS[k][2], lw=1.4 if grpo else 0.9, marker="o", ms=3.2 if grpo else 2.6, zorder=4 if grpo else 3,
                label=F.RUNS[k][0].replace(", hint-blind reward", ", hint-blind"))
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_ylim(0.06, 0.14)
    ax.yaxis.set_major_locator(F.MultipleLocator(0.02))
    ax.set_xlabel("RL step (from the base model)")
    ax.set_ylabel("Strategy diversity")
    h, n = ax.get_legend_handles_labels()
    ax.legend(h[::-1], n[::-1], loc="upper right", fontsize=6.4)
    F.save(fig, "figA_over_training", F.COL_W)


def figA_training():
    import re
    fig, ax = plt.subplots(figsize=(F.COL_W, 2.1))
    acc = lambda f: [float(v) for v in re.findall(r"eval/math/accuracy': ([0-9.]+)", Path(f).read_text(errors="ignore"))][:5]
    K = Path("/data/sjl6932/Multitudes/out/keepdiv")
    for lab, f, col, mk in ((f"SFT{I.ARROW}GRPO", ROOT / "out/idea1/rl_A.log", F.BLUE, "D"), ("Hints only", ROOT / "out/idea1/rl_C.log", F.ORANGE, "s"),
                            ("Ours", ROOT / "out/idea1/rl_B.log", F.VERMILION, "o"), ("KL penalty", K / "rl_E1.log", F.GREEN, "v")):
        v = acc(f)
        print(lab, v)
        ax.plot([50 * i for i in range(len(v))], v, color=col, marker=mk, ms=3.6, mec="white", mew=0.4, label=lab)
    ax.set_xlabel("RL step (from SFT)")
    ax.set_ylabel("MATH-500 accuracy (greedy)")
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.yaxis.set_major_locator(F.MultipleLocator(0.05))
    ax.set_ylim(0.595, 0.775)
    ax.yaxis.set_major_formatter(F.PercentFormatter(1.0, decimals=0))
    ax.legend(loc="lower right")
    F.save(fig, "figA_training", F.COL_W)


if __name__ == "__main__":
    want = sys.argv[1:]
    for name, fn in (("1", fig1), ("2", fig2), ("3", fig3), ("4", fig4), ("5", fig5), ("6", fig6), ("A", None)):
        if want and name not in want:
            continue
        if fn:
            fn()
        else:
            reworded(F.fig5, "", "figA_where")
            figA_over_training()
            reworded(F.fig4, "", "figA_forced")
            figA_training()
