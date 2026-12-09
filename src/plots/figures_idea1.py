"""Paper figures for the ACL paper (acl2/), v2 (Dec 7): one style for every figure, model names as in the paper.
  /data/szp6118/conda-envs/cbd/bin/python src/plots/figures_idea1.py     -> acl2/figure/fig{6,7,8,9,10}_*.{pdf,png}

Every model keeps one colour AND one marker in every figure (MODELS), so figures read in grey print too.
Fig 6  (full): (a) differ on plain prompts per model; (b) strategy mix of correct answers on plain prompts.
Fig 7  (column): accuracy vs differ, with the weight-interpolation curve (out/idea1/interp.json); direct labels.
Fig 8  (column, appendix): greedy MATH-500 accuracy during RL from SFT.
Fig 9  (full): pass@k, k = 1..256: (a) all models, (b) zoom k >= 16, (c) minus SFT->GRPO with 95% bootstrap CIs.
Fig 10 (full, appendix): adherence under each hint.
Sources: out/idea1/eval.md and out/idea1/eval/*_text_plain.blind.jsonl (hint-blind labels), out/idea1/passk/."""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "plots"))
import figures as F  # noqa: E402  (rcParams, colours, helpers)
from figures import plt  # noqa: E402

F.FIG = ROOT / "acl2" / "figure"
EVAL = ROOT / "out/idea1/eval.md"
EVDIR = ROOT / "out/idea1/eval"
INTERP = ROOT / "out/idea1/interp.json"
plt.rcParams.update({"axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e4e4e4", "grid.linewidth": 0.5,
                     "axes.axisbelow": True})

ARROW = "→"
# eval.md name: label, colour, marker, line width
MODELS = {
    "base": ("Base", "#b0b0b0", "o", 1.0),
    "grpo": ("GRPO (from base)", F.BLACK, "s", 1.0),
    "sft": ("SFT", F.SKY, "^", 1.0),
    "A": (f"SFT{ARROW}GRPO", F.BLUE, "D", 1.0),
    "E1": (f"SFT{ARROW}GRPO + KL", F.GREEN, "v", 1.0),
    "E2": (f"SFT{ARROW}unlikeliness", F.PURPLE, "P", 1.0),
    "B": ("Ours", F.VERMILION, "*", 1.6),
    "D": ("Ours, 25% unhinted", F.ORANGE, "X", 1.0),
}
MS = {"*": 6.5}  # star needs to be larger to look the same size


def ms(m, base=3.6):
    return MS.get(MODELS[m][2], base)


def pct(s):
    return float(s.strip().rstrip("%")) / 100


def text_table():
    rows = F.md_rows(EVAL, "model", section="## Text")
    out = {}
    for r in rows:
        out[r[0]] = dict(acc=pct(r[1]), differ=float(r[2]), adh=[pct(v) for v in r[5].split("/")],
                         cs=float(r[6].replace("−", "-")))
    return out


def mix(m):
    """Share of correct plain-prompt answers per strategy group (hint-blind labels)."""
    c = collections.Counter()
    for line in open(EVDIR / f"{m}_text_plain.blind.jsonl"):
        r = json.loads(line)
        c.update(t for ok, t in zip(r["correct"], r["type"]) if ok and t)
    n = sum(c.values())
    groups = {g: c.pop(g, 0) / n for g in ("direct_computation", "brute_force", "casework_enumeration",
                                            "coordinate_geometry")}
    groups["other"] = sum(c.values()) / n
    return groups


# ---------------------------------------------------------------- Fig 6
def fig6(T):
    order = [m for m in ("grpo", "sft", "A", "E1", "E2", "B") if m in T]
    y = np.arange(len(order))[::-1].astype(float)
    y[order.index("sft"):] -= 0  # rows below the base-model row share one block
    fig, (a, b) = plt.subplots(1, 2, figsize=(F.FULL_W, 2.0), sharey=True,
                               gridspec_kw=dict(width_ratios=[1, 1.45], wspace=0.08))
    for ax in (a, b):
        ax.grid(False)
        ax.grid(True, axis="x", color="#e4e4e4", lw=0.5)
    for yi, m in zip(y, order):
        v = T[m]["differ"]
        a.barh(yi, v, height=0.62, color=MODELS[m][1], lw=0)
        a.text(v + 0.006, yi, f"{v:.3f}", va="center", fontsize=6.5, zorder=4,
               fontweight="bold" if m == "B" else "normal",
               bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
    if "base" in T:
        a.axvline(T["base"]["differ"], color=F.GREY, lw=0.7, ls=(0, (3, 2)))
        a.text(T["base"]["differ"] + 0.004, y[0] + 0.55, "base model", fontsize=6, color=F.GREY, va="bottom")
    a.set_yticks(y, [MODELS[m][0] for m in order])
    a.set_xlim(0, 0.37)
    a.set_xlabel("Differ on prompts without hints")
    a.axhline((y[0] + y[1]) / 2, color=F.LGREY, lw=0.6)
    F.letter(a, "a", x=-0.62, y=1.13)

    groups = [("direct_computation", "Direct computation", "#d9d9d9"), ("brute_force", "Brute force", F.ORANGE),
              ("casework_enumeration", "Casework", F.GREEN), ("coordinate_geometry", "Coordinates", F.BLUE),
              ("other", "Other 17 types", "#8c8c8c")]
    for yi, m in zip(y, order):
        g = mix(m)
        left = 0
        for key, _, col in groups:
            b.barh(yi, g[key], left=left, height=0.62, color=col, lw=0.4, edgecolor="white")
            if key != "direct_computation" and key != "other" and g[key] >= 0.05:
                b.text(left + g[key] / 2, yi, f"{100 * g[key]:.0f}", ha="center", va="center", fontsize=5.8,
                       color="white" if key in ("coordinate_geometry", "casework_enumeration") else F.BLACK)
            left += g[key]
    b.set_xlim(0.5, 1.0)
    b.xaxis.set_major_formatter(F.PercentFormatter(1.0, decimals=0))
    b.set_xlabel("Share of correct answers (x-axis starts at 50%)")
    b.axhline((y[0] + y[1]) / 2, color=F.LGREY, lw=0.6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in groups]
    b.legend(handles, [n for _, n, _ in groups], ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.99),
             fontsize=6, handlelength=1.0, columnspacing=0.8)
    F.letter(b, "b", x=-0.03, y=1.13)
    F.save(fig, "fig6_teach_keep")


# ---------------------------------------------------------------- Fig 7
def fig7(T):
    fig, ax = plt.subplots(figsize=(F.COL_W, 2.6))
    ax.grid(False)
    if INTERP.exists():
        pts = sorted(json.loads(INTERP.read_text()), key=lambda p: p["alpha"])
        ax.plot([p["acc"] for p in pts], [p["differ"] for p in pts], color=F.GREY, lw=0.9, ls=(0, (4, 2)),
                marker="o", ms=2.2, mfc="white", mec=F.GREY, mew=0.7, zorder=1,
                label="Weight interpolation")
        for p in pts:
            if 0 < p["alpha"] < 1:
                ax.annotate(f"$\\alpha{{=}}{p['alpha']:g}$", (p["acc"], p["differ"]), fontsize=5.8, color=F.GREY,
                            xytext=(-3, -3), textcoords="offset points", ha="right", va="top")
    for m in ("sft", "grpo", "A", "E1", "E2", "D", "B"):
        if m not in T:
            continue
        lab, col, mk, _ = MODELS[m]
        ax.plot(T[m]["acc"], T[m]["differ"], mk, color=col, ms=ms(m, 4.2), mec="white", mew=0.4, zorder=3,
                ls="", label=lab)
    ax.set_xlim(0.50, 0.745)
    ax.set_ylim(0.03, 0.345)
    ax.set_xlabel("Accuracy on MATH-500")
    ax.set_ylabel("Strategy diversity (differ)")
    ax.xaxis.set_major_formatter(F.PercentFormatter(1.0, decimals=0))
    leg = ax.legend(loc="lower left", fontsize=5.6, frameon=True, framealpha=1, edgecolor="#bbbbbb", fancybox=False,
                    borderpad=0.4, handletextpad=0.3, labelspacing=0.25, numpoints=1)
    leg.get_frame().set_linewidth(0.5)
    F.save(fig, "fig7_tradeoff", F.COL_W)


# ---------------------------------------------------------------- Fig 8
def math_curve(run):
    K = Path("/data/sjl6932/Multitudes/out/keepdiv")
    acc = lambda f: [float(v) for v in re.findall(r"eval/math/accuracy': ([0-9.]+)", f.read_text(errors="ignore"))]
    if run == "E2":
        a, b = K / "rl_E2.log", K / "rl_E2_from50.log"
        return (acc(a)[:2] + acc(b)[1:4]) if a.exists() and b.exists() else None
    log = K / "rl_E1.log" if run == "E1" else ROOT / f"out/idea1/rl_{run}.log"
    return acc(log)[:5] if log.exists() else None


def fig8():
    fig, ax = plt.subplots(figsize=(F.COL_W, 2.2))
    for run in ("A", "E1", "E2", "D", "B"):
        v = math_curve(run)
        if v:
            lab, col, mk, lw = MODELS[run]
            ax.plot([50 * i for i in range(len(v))], v, color=col, marker=mk, ms=ms(run), lw=lw, label=lab,
                    mec="white", mew=0.4)
    ax.set_xlabel(f"RL step (from SFT)")
    ax.set_ylabel("MATH-500 accuracy (greedy)")
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.yaxis.set_major_locator(F.MultipleLocator(0.04))
    ax.yaxis.set_major_formatter(F.PercentFormatter(1.0, decimals=0))
    ax.legend(fontsize=6, loc="lower right", ncol=1)
    F.save(fig, "fig8_training", F.COL_W)


# ---------------------------------------------------------------- Fig 9
def fig9():
    sys.path.insert(0, str(ROOT / "src" / "ttk"))
    from passk import load, pass_at, KS
    names = ("base", "sft", "grpo", "A", "B")
    D = {m: load(m) for m in names}
    n = min(min(len(v) for v in d.values()) for d in D.values())
    pids = sorted(D["A"])
    P = {m: {k: np.array([pass_at(n, sum(D[m][p][:n]), k) for p in pids]) for k in KS if k <= n} for m in D}
    ks = sorted(P["A"])
    fig, axs = plt.subplots(1, 3, figsize=(F.FULL_W, 2.05), gridspec_kw=dict(wspace=0.36, width_ratios=[1, 1, 1]))
    a, z, c = axs

    def curve(ax, m, kk):
        lab, col, mk, lw = MODELS[m]
        ax.plot(kk, [100 * P[m][k].mean() for k in kk], color=col, marker=mk, ms=ms(m, 3.0), lw=lw, label=lab,
                mec="white", mew=0.4, zorder=3 if m == "B" else 2)

    for m in names:
        curve(a, m, ks)
    a.set_ylim(15, 100)
    a.set_ylabel("pass@$k$ (%)")
    a.legend(fontsize=5.8, loc="lower right")
    zk = [k for k in ks if k >= 16]
    for m in names:
        curve(z, m, zk)
    z.set_ylim(79, 98.5)
    z.set_ylabel("pass@$k$ (%), $k \\geq 16$")
    a.add_patch(plt.Rectangle((14, 79), 300, 19.5, fill=False, ec=F.GREY, lw=0.5, ls=(0, (2, 1.5)), zorder=4))

    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(pids), len(pids)) for _ in range(2000)]
    c.axhline(0, color=MODELS["A"][1], lw=0.9)
    c.text(1.1, 0.12, f"SFT{ARROW}GRPO", fontsize=5.8, color=MODELS["A"][1], va="bottom")
    for m in ("grpo", "B"):
        lab, col, mk, lw = MODELS[m]
        d = {k: 100 * (P[m][k] - P["A"][k]) for k in ks}
        lo = [np.percentile([d[k][i].mean() for i in idx], 2.5) for k in ks]
        hi = [np.percentile([d[k][i].mean() for i in idx], 97.5) for k in ks]
        c.fill_between(ks, lo, hi, color=col, alpha=0.15, lw=0)
        c.plot(ks, [d[k].mean() for k in ks], color=col, marker=mk, ms=ms(m, 3.0), lw=lw, label=lab,
               mec="white", mew=0.4)
    c.set_ylabel(f"pass@$k$ minus SFT{ARROW}GRPO (pts)")
    c.legend(fontsize=5.8, loc="lower right")
    for ax in axs:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("$k$")
        ax.grid(True, axis="both", color="#ececec", lw=0.5)
        ax.minorticks_off()
    for ax in (a, c):
        ax.set_xticks([1, 4, 16, 64, 256], ["1", "4", "16", "64", "256"])
    z.set_xticks([16, 32, 64, 128, 256], ["16", "32", "64", "128", "256"])
    for ax, s in zip(axs, "abc"):
        F.letter(ax, s, x=-0.30)
    F.save(fig, "fig9_passk")


# ---------------------------------------------------------------- Fig 10 (appendix)
def fig10(T):
    order = [m for m in ("grpo", "sft", "A", "E1", "E2", "B", "D") if m in T]
    hints = ["Direct computation", "Brute force", "Coordinates", "Casework"]
    fig, ax = plt.subplots(figsize=(F.FULL_W, 1.9))
    w = 0.8 / len(order)
    for k, m in enumerate(order):
        xs = [h + (k - (len(order) - 1) / 2) * w for h in range(4)]
        ax.bar(xs, T[m]["adh"], width=w * 0.92, color=MODELS[m][1], lw=0, label=MODELS[m][0])
    ax.set_xticks(range(4), hints)
    ax.set_ylabel("Adherence")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(F.PercentFormatter(1.0, decimals=0))
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6)
    F.save(fig, "fig10_adherence")


if __name__ == "__main__":
    T = text_table()
    fig6(T)
    fig7(T)
    fig8()
    fig9()
    fig10(T)
