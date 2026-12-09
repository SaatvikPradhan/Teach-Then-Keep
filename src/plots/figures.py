"""Report figures (v2, Dec 2: restyled for publication). Reads the result files, writes out/figures/fig*.{pdf,png}.
  /data/szp6118/conda-envs/cbd/bin/python src/plots/figures.py
Style: sized for the ACL template (column 7.7 cm, text width 16 cm) so they go in at 100%; Times-metric serif + STIX
maths at 8/7 pt to match the body; no titles inside the plots (the message is in the caption), bold panel letters only;
Okabe-Ito colours, one colour per run in every figure; thin lines and error bars; no grid.
Fig 1: RL - base distinct strategies at a matched number of correct solutions, 12 released pairs (out/results_128.md).
Fig 2: strategy diversity (differ, no hints) on MATH-500 over training (a) and each variant minus GRPO at step 200 (b)
       (out/stage2/ckpt_eval.md, section "plain").
Fig 3: step 200 with hints, original vs hint-blind judge: cross - same (a, out/stage2/ckpt_eval_blind.md) and the share
       of correct answers under hints 1-3 labeled with the hinted strategy (b, from out/stage2/ckpt_eval_blind/).
Fig 4: forced openings, no training (/data/sjl6932/Multitudes/out/phase1): rare-strategy retention by opening length,
       clean sources (a, report_len.md); lift over the model's own rate, short opening vs text instruction (b, report.md).
Fig 5: where RL narrows: base vs GRPO differ by MATH subject (a) and level (b) (out/stage2/why.json)."""
import json
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MultipleLocator, PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out"
FIG = OUT / "figures"
CM = 1 / 2.54
COL_W, FULL_W = 7.7 * CM, 16.0 * CM  # ACL column and text width

# Okabe-Ito
BLACK, GREY, LGREY = "#000000", "#8c8c8c", "#cfcfcf"
BLUE, VERMILION, ORANGE, SKY, GREEN, PURPLE = "#0072B2", "#D55E00", "#E69F00", "#56B4E9", "#009E73", "#CC79A7"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": BLACK, "axes.labelpad": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "lines.linewidth": 1.0, "lines.markersize": 3.2, "lines.markeredgewidth": 0.8,
    "legend.frameon": False, "legend.handlelength": 1.5, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.3,
    "legend.columnspacing": 1.0, "legend.labelspacing": 0.3, "errorbar.capsize": 0,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

# one short name and one colour per run, used in every figure
RUNS = {  # ckpt_eval.md name: (short label, two-line label, colour)
    "(i) plain GRPO": ("GRPO", "GRPO", BLACK),
    "(ii) mindsets only": ("Hints only", "Hints\nonly", SKY),
    "(iii) novelty only": ("Novelty only", "Novelty\nonly", GREEN),
    "(iv) full method": (r"Hints + novelty $\lambda{=}0.5$", "Hints+nov.\n" + r"$\lambda{=}0.5$", ORANGE),
    "(iv) full method, λ 2": (r"Hints + novelty $\lambda{=}2$", "Hints+nov.\n" + r"$\lambda{=}2$", VERMILION),
    "(iv) full method, λ 2, hint-blind judge": (r"Hints + novelty $\lambda{=}2$, hint-blind reward", "Hints+nov. " + r"$\lambda{=}2$" + "\nblind reward", PURPLE),
}


def md_rows(path, header_start, section=None):
    """Cell strings of each row of the first markdown table whose header starts with header_start (after the first
    heading line that starts with `section`, if given). Bold markers are stripped."""
    lines = path.read_text().splitlines()
    if section:
        lines = lines[next(k for k, line in enumerate(lines) if line.startswith(section)) + 1:]
    for i, line in enumerate(lines):
        if line.startswith("| " + header_start):
            rows = []
            for row in lines[i + 2:]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip().strip("*") for c in row.strip().strip("|").split("|")])
            return rows
    raise ValueError(f"no table starting {header_start!r} in {path}")


def est_ci(cell):
    """'+0.007 [-0.001, +0.017]' -> (0.007, -0.001, 0.017)"""
    x = [float(v) for v in re.findall(r"[+-]?\d*\.?\d+", cell.replace("−", "-"))]
    return x[0], x[1], x[2]


def letter(ax, s, x=-0.16, y=1.03):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontweight="bold", fontsize=8, ha="left", va="bottom")


def save(fig, name, width=FULL_W):
    """Narrow the figure until its tight bounding box is exactly `width` wide (labels included), so LaTeX includes it
    at 100% and the 7-8 pt text stays 7-8 pt in the paper."""
    FIG.mkdir(parents=True, exist_ok=True)
    pad = 2 * plt.rcParams["savefig.pad_inches"]
    for _ in range(8):
        fig.canvas.draw()
        over = fig.get_tightbbox(fig.canvas.get_renderer()).width + pad - width
        if abs(over) < 0.003:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w - over, h)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {FIG / name}.pdf/.png")


def dot(ax, x, y, lo, hi, color, filled=True, horizontal=True, ms=3.4, zorder=3):
    """A point estimate with a thin 95% CI bar and no caps."""
    err = [[x - lo], [hi - x]] if horizontal else [[y - lo], [hi - y]]
    kw = dict(xerr=err) if horizontal else dict(yerr=err)
    ax.errorbar(x, y, fmt="o", ms=ms, color=color, mfc=color if filled else "white", mec=color, mew=0.8,
                elinewidth=0.8, zorder=zorder, **kw)


# ---------------------------------------------------------------- Fig 1: RL narrows strategies across 12 pairs
OURS = "Qwen2.5-Math-1.5B (Oat-Zero)"  # the pair Stage 2 trains from


def fig1():
    rows = [(r[0], *est_ci(r[3]), int(r[4])) for r in md_rows(OUT / "results_128.md", "Pair (RL recipe)")]
    fig, ax = plt.subplots(figsize=(COL_W, 2.45))
    for y, (name, est, lo, hi, n) in enumerate(rows):
        sig = hi < 0 or lo > 0
        dot(ax, est, y, lo, hi, VERMILION if name == OURS else BLUE if sig else SKY, filled=sig)
        ax.text(1.0, y, f"{n}", transform=ax.get_yaxis_transform(), va="center", ha="right", fontsize=6.5, color=GREY)
    ax.text(1.0, -1, "$n$", transform=ax.get_yaxis_transform(), va="center", ha="right", fontsize=6.5, color=GREY)
    ax.axvline(0, color=GREY, lw=0.6, zorder=1)
    labels = [r[0].replace(" (SimpleRL-Zoo)", "").replace("(Oat-Zero)", "(OZ)") + (r"$^\dagger$" if r[0] == OURS else "")
              for r in rows]
    ax.set_yticks(range(len(rows)), labels)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(rows) - 0.5, -1.5)
    ax.set_xlim(-0.85, 0.75)
    ax.xaxis.set_major_locator(MultipleLocator(0.4))
    ax.xaxis.set_minor_locator(MultipleLocator(0.2))
    ax.set_xlabel(r"$\Delta$ distinct strategies per problem (RL $-$ base)")
    save(fig, "fig1_rl_narrows", COL_W)


# ---------------------------------------------------------------- Fig 2: diversity over training, no hints
def fig2():
    rows = md_rows(OUT / "stage2" / "ckpt_eval.md", "step", section="## plain")
    base = next(float(r[5]) for r in rows if r[0] == "0")
    runs = {}
    for r in rows:
        if r[0] != "0":
            runs.setdefault(r[1], []).append((int(r[0]), float(r[5]), r[7]))
    order = list(RUNS)
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 2.0), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.32})

    for k in order[::-1]:  # GRPO drawn last, on top
        label, _, color = RUNS[k]
        steps = [0] + [s for s, _, _ in runs[k]]
        vals = [base] + [d for _, d, _ in runs[k]]
        grpo = k == order[0]
        a.plot(steps, vals, color=color, lw=1.3 if grpo else 0.9, marker="o", ms=3.0 if grpo else 2.4,
               zorder=4 if grpo else 3, label=label)
    a.set_xticks([0, 50, 100, 150, 200])
    a.set_xlim(-6, 206)
    a.set_ylim(0.06, 0.14)
    a.yaxis.set_major_locator(MultipleLocator(0.02))
    a.yaxis.set_minor_locator(MultipleLocator(0.01))
    a.set_xlabel("RL training step")
    a.set_ylabel("Strategy diversity (differ)")
    handles, labels = a.get_legend_handles_labels()
    a.legend(handles[::-1], labels[::-1], loc="upper right", ncol=2)
    letter(a, "a", x=-0.19)

    gap = base - next(d for s, d, _ in runs[order[0]] if s == 200)
    b.axhline(0, color=BLACK, lw=0.6, zorder=1)
    b.axhline(gap, color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    b.text(4.45, gap - 0.002, "base model", fontsize=6.5, color=GREY, ha="right", va="top")
    for x, k in enumerate(order[1:]):
        est, lo, hi = est_ci(next(c for s, _, c in runs[k] if s == 200))
        dot(b, x, est, lo, hi, RUNS[k][2], horizontal=False)
    b.set_xticks(range(len(order) - 1), [RUNS[k][1] for k in order[1:]])
    b.tick_params(axis="x", length=0, pad=3)
    b.set_xlim(-0.5, len(order) - 1.5)
    b.set_ylim(-0.015, 0.075)
    b.yaxis.set_major_locator(MultipleLocator(0.02))
    b.yaxis.set_minor_locator(MultipleLocator(0.01))
    b.set_ylabel(r"$\Delta$ differ vs. GRPO (step 200)")
    letter(b, "b", x=-0.22)
    save(fig, "fig2_diversity_training")


# ---------------------------------------------------------------- Fig 3: original vs hint-blind judge, with hints
HINT_TYPE = {1: "brute_force", 2: "coordinate_geometry", 3: "casework_enumeration"}
F3_RUNS = [("(i) plain GRPO", "i_grpo"), ("(iv) full method", "iv_full"), ("(iv) full method, λ 2", "iv_full_l2"),
           ("(iv) full method, λ 2, hint-blind judge", "iv_full_l2_blind")]
JUDGES = [("old", "type_old", "Ordinary judge", BLUE), ("blind", "type", "Hint-blind judge", ORANGE)]


def hinted_share(stem, key, reps=2000):
    """Share of correct answers under hints 1-3 whose `key` label is the hinted strategy, 95% bootstrap CI over
    problems."""
    rows = [json.loads(line) for line in open(OUT / "stage2" / "ckpt_eval_blind" / f"{stem}_s200_hints.typed.jsonl")]
    hit = np.array([sum(t == HINT_TYPE[h] for h, c, t in zip(r["hint"], r["correct"], r[key]) if c and h in HINT_TYPE)
                    for r in rows])
    tot = np.array([sum(1 for h, c in zip(r["hint"], r["correct"]) if c and h in HINT_TYPE) for r in rows])
    idx = np.random.default_rng(0).integers(0, len(rows), (reps, len(rows)))
    lo, hi = np.percentile(hit[idx].sum(1) / tot[idx].sum(1), [2.5, 97.5])
    return hit.sum() / tot.sum(), lo, hi


def fig3():
    rows = md_rows(OUT / "stage2" / "ckpt_eval_blind.md", "run", section="## With hints")
    cms = {(r[0], r[1]): est_ci(r[6]) for r in rows}
    panels = [
        ("a", r"Cross $-$ same", {(run, j): cms[(run, j)] for run, _ in F3_RUNS for j, *_ in JUDGES}, (-0.01, 0.42),
         0.1, None, "{:+.2f}"),
        ("b", "Labeled with the hinted strategy", {(run, j): hinted_share(stem, key) for run, stem in F3_RUNS
                                                   for j, key, *_ in JUDGES}, (0, 0.52), 0.1, PercentFormatter(1, 0),
         "{:.0%}"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 1.95), gridspec_kw={"wspace": 0.3})
    w = 0.36
    for ax, (let, ylabel, vals, ylim, step, fmt, vfmt) in zip(axes, panels):
        for off, (j, _, name, color) in zip((-w / 2, w / 2), JUDGES):
            for x, (run, _) in enumerate(F3_RUNS):
                est, lo, hi = vals[(run, j)]
                ax.bar(x + off, est, width=w, color=color, lw=0, zorder=2)
                ax.errorbar(x + off, est, yerr=[[est - lo], [hi - est]], fmt="none", ecolor=BLACK, elinewidth=0.6,
                            capsize=1.3, capthick=0.6, zorder=3)
                if run == "(iv) full method, λ 2":
                    ax.text(x + off, hi + 0.012 * (ylim[1] - ylim[0]), vfmt.format(est), ha="center", va="bottom",
                            fontsize=6.5)
        ax.axhline(0, color=BLACK, lw=0.6, zorder=4)
        ax.set_xticks(range(len(F3_RUNS)), [RUNS[r][1] for r, _ in F3_RUNS])
        ax.tick_params(axis="x", length=0, pad=3)
        ax.spines["bottom"].set_visible(False)
        ax.set_xlim(-0.6, len(F3_RUNS) - 0.4)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_minor_locator(MultipleLocator(step / 2))
        if fmt:
            ax.yaxis.set_major_formatter(fmt)
        ax.set_ylabel(ylabel)
        letter(ax, let, x=-0.17)
    axes[0].legend(handles=[Patch(facecolor=c, lw=0, label=n) for *_, n, c in JUDGES],
                   loc="upper left", handlelength=1.0)
    save(fig, "fig3_judge_check")


# ---------------------------------------------------------------- Fig 4: forced openings (teammate's Phase 1 probe)
PHASE1 = Path("/data/sjl6932/Multitudes/out/phase1")  # the forced-openings run (report.md, report_len.md)
MODELS = [("base", "Base", BLUE), ("oatzero", "Oat-Zero", VERMILION)]


def fig4():
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 2.0), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.3})
    for k, (key, name, color) in enumerate(MODELS):
        rows = md_rows(PHASE1 / "report_len.md", "opening", section=f"## {key}, probe A, base + human")
        x = np.arange(len(rows)) + (k - 0.5) * 0.08
        est, lo, hi = np.array([est_ci(r[3]) for r in rows]).T / 100
        a.errorbar(x, est, yerr=[est - lo, hi - est], color=color, marker="o", ms=3.0, elinewidth=0.8, label=name,
                   zorder=3)
        if k == 0:
            ticks = [("Short" if r[0].startswith("short") else r[0].split(" ")[0]) + f"\n({r[1]})" for r in rows]
    a.axhline(0.5, color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    a.text(3.25, 0.49, "go threshold", fontsize=6.5, color=GREY, ha="right", va="top")
    a.set_xticks(range(len(ticks)), ticks)
    a.set_xlim(-0.3, 3.3)
    a.set_ylim(0, 0.55)
    a.yaxis.set_major_locator(MultipleLocator(0.1))
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.set_xlabel("Forced opening: share of the source solution (median tokens)")
    a.set_ylabel("Rare-strategy retention")
    a.legend(loc="lower right")
    letter(a, "a", x=-0.13)

    conds = [("text (instruction)", "Text instruction", False), ("open (cont)", "Forced opening", True)]
    for k, (key, name, color) in enumerate(MODELS):
        rows = md_rows(PHASE1 / "report.md", "condition", section=f"## {key}, probe A")
        for j, (cond, _, filled) in enumerate(conds):
            r = next(r for r in rows if r[0] == cond and r[1] == "rare")
            est, lo, hi = np.array(est_ci(r[5])) * 100
            dot(b, k + (j - 0.5) * 0.28, est, lo, hi, color, filled=filled, horizontal=False)
    b.set_xticks(range(len(MODELS)), [m[1] for m in MODELS])
    b.tick_params(axis="x", length=0, pad=3)
    b.set_xlim(-0.55, 1.55)
    b.set_ylim(0, 17)
    b.yaxis.set_major_locator(MultipleLocator(5))
    b.yaxis.set_minor_locator(MultipleLocator(1))
    b.set_ylabel("Lift over own rate (points)")
    b.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.4, color=GREY, mfc="white" if not f else GREY, mew=0.8,
                             label=n) for _, n, f in conds], loc="upper right")
    letter(b, "b", x=-0.2)
    save(fig, "fig4_forced_openings")


# ---------------------------------------------------------------- Fig 5: where RL narrows (subject, level)
def fig5():
    w = json.loads((OUT / "stage2" / "why.json").read_text())
    subj = sorted(w["subject"].items(), key=lambda kv: kv[1]["base"])
    groups = [("a", subj + [("All", w["all"])]), ("b", [(f"Level {k}", v) for k, v in list(w["level"].items())[::-1]])]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.05), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.55})
    for ax, (let, items) in zip(axes, groups):
        for y, (name, v) in enumerate(items):
            ax.plot([v["base"], v["grpo"]], [y, y], color=LGREY, lw=1.0, zorder=1)
            ax.plot(v["base"], y, "o", ms=3.6, color=BLUE, zorder=3)
            ax.plot(v["grpo"], y, "o", ms=3.6, color=VERMILION, zorder=3)
            ax.text(1.0, y, f"{v['n']}", transform=ax.get_yaxis_transform(), va="center", ha="right", fontsize=6.5,
                    color=GREY)
        ax.text(1.0, len(items) - 0.1, "$n$", transform=ax.get_yaxis_transform(), va="center", ha="right",
                fontsize=6.5, color=GREY)
        names = [n.replace("Counting & Probability", "Counting & Prob.") + ("*" if v["ci"][1] < 0 else "")
                 for n, v in items]
        ax.set_yticks(range(len(items)), names)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.spines["left"].set_visible(False)
        ax.set_ylim(-0.6, len(items) + 0.3)
        ax.set_xlim(0, 0.25)
        ax.xaxis.set_major_locator(MultipleLocator(0.05))
        ax.set_xlabel("Strategy diversity (differ)")
        letter(ax, let, x=-0.33 if let == "a" else -0.25)
    axes[0].axhline(len(items) and len(groups[0][1]) - 1.5, color=LGREY, lw=0.5)
    axes[1].legend(handles=[Line2D([], [], ls="", marker="o", ms=3.6, color=BLUE, label="Base"),
                            Line2D([], [], ls="", marker="o", ms=3.6, color=VERMILION, label="GRPO, step 200")],
               loc="upper right", bbox_to_anchor=(0.88, 1.02))
    save(fig, "fig5_where_narrows")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
