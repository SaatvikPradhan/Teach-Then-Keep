"""Paper figures for Idea 1 (teach, then keep). Same style as src/figures.py. Re-run after run D / E1 / E2 finish:
rows that are not there yet are skipped, so the figures fill in by themselves.
  /data/szp6118/conda-envs/cbd/bin/python src/figures_idea1.py      -> acl/figure/fig6_*.pdf, fig7_*.pdf, fig8_*.pdf

Fig 6 (full width): (a) differ on plain prompts, (b) adherence under the brute-force / coordinates / casework hints,
       for GRPO from base, SFT, SFT+GRPO, ours (and run D when in). Source: out/idea1/eval.md (text, hint-blind judge).
Fig 7 (column): accuracy vs differ on plain prompts. Points from out/idea1/eval.md; the weight-interpolation curve from
       out/idea1/interp.json if present: [{"alpha": 0.5, "acc": 0.66, "differ": 0.08}, ...] (from E0).
Fig 8 (column): MATH-500 accuracy during RL (every 50 steps) for SFT+GRPO (A), ours (B) and run D, from the RL logs."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import figures as F  # noqa: E402  (style, colours, helpers)
from figures import plt, Line2D  # noqa: E402

F.FIG = ROOT / "acl" / "figure"
EVAL = ROOT / "out/idea1/eval.md"
INTERP = ROOT / "out/idea1/interp.json"

# eval.md model name: (label, colour). Order = order in the figures. E1/E2 appear once they are in eval.md.
MODELS = {
    "base": ("Base", F.LGREY),
    "grpo": ("GRPO (from base)", F.BLACK),
    "sft": ("SFT only", F.SKY),
    "A": ("SFT + GRPO", F.GREY),
    "E1": ("SFT + GRPO + KL", F.GREEN),
    "E2": ("SFT + unlikeliness", F.PURPLE),
    "B": (r"Ours ($\lambda{=}2$)", F.VERMILION),
    "D": (r"Ours ($\lambda{=}1$, 25% unhinted)", F.ORANGE),
}


def pct(s):
    return float(s.strip().rstrip("%")) / 100


def text_table():
    """{model: dict(acc, differ, adh=[d, bf, co, ca], cs)} from the text table of eval.md."""
    rows = F.md_rows(EVAL, "model", section="## Text")
    out = {}
    for r in rows:
        name = r[0]
        adh = [pct(v) for v in r[5].split("/")]
        out[name] = dict(acc=pct(r[1]), differ=float(r[2]), adh=adh, cs=float(r[6].replace("−", "-")))
    return out


def fig6(T):
    names = [m for m in ("grpo", "sft", "A", "E1", "E2", "B", "D") if m in T]
    fig, (a, b) = plt.subplots(1, 2, figsize=(F.FULL_W, 1.9), gridspec_kw=dict(width_ratios=[1, 1.5], wspace=0.35))
    x = range(len(names))
    a.bar(x, [T[m]["differ"] for m in names], color=[MODELS[m][1] for m in names], width=0.7, lw=0, zorder=2)
    if "base" in T:
        a.axhline(T["base"]["differ"], color=F.GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
        a.text(-0.45, T["base"]["differ"] + 0.005, "base model", fontsize=6.5, color=F.GREY, ha="left", va="bottom")
    a.set_xticks(list(x))
    short = {"grpo": "GRPO\n(base)", "sft": "SFT", "A": "SFT\n+GRPO", "E1": "+KL", "E2": "+unlik.",
             "B": "Ours\n\u03bb=2", "D": "Ours\n25% unh."}
    a.set_xticklabels([short.get(m, m) for m in names], fontsize=5.8)
    a.set_ylabel("Differ, no hint")
    F.letter(a, "a", x=-0.22)

    hints = ["Brute force", "Coordinates", "Casework"]
    w = 0.8 / len(names)
    for k, m in enumerate(names):
        xs = [h + (k - (len(names) - 1) / 2) * w for h in range(3)]
        b.bar(xs, T[m]["adh"][1:], width=w, color=MODELS[m][1], lw=0, zorder=2, label=MODELS[m][0])
    b.set_xticks(range(3))
    b.set_xticklabels(hints)
    b.set_ylabel("Adherence")
    b.yaxis.set_major_formatter(F.PercentFormatter(1.0, decimals=0))
    b.legend(ncol=2, loc="upper right", fontsize=6)
    F.letter(b, "b", x=-0.13)
    F.save(fig, "fig6_teach_keep")


def fig7(T):
    fig, ax = plt.subplots(figsize=(F.COL_W, 2.9))
    if INTERP.exists():
        pts = sorted(json.loads(INTERP.read_text()), key=lambda p: p["alpha"])
        ax.plot([p["acc"] for p in pts], [p["differ"] for p in pts], color=F.LGREY, lw=1.0, marker="o", ms=2.2,
                zorder=1, label="Interpolation SFT $\\to$ SFT+GRPO")
        for p in pts:
            if p["alpha"] in (0.25, 0.5):
                ax.annotate(f"$\\alpha$={p['alpha']:g}", (p["acc"], p["differ"]), fontsize=5.5, color=F.GREY,
                            xytext=(-4, -9), textcoords="offset points")
    for m in ("grpo", "sft", "A", "E1", "E2", "B", "D"):
        if m in T:
            ax.plot(T[m]["acc"], T[m]["differ"], "o", color=MODELS[m][1], ms=4, zorder=3, label=MODELS[m][0])
    ax.set_xlabel("Accuracy, MATH-500 (no hint)")
    ax.set_ylabel("Differ, no hint")
    ax.xaxis.set_major_formatter(F.PercentFormatter(1.0, decimals=0))
    ax.legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2, frameon=False)
    F.save(fig, "fig7_tradeoff", F.COL_W)


def math_curve(run):
    """Greedy MATH-500 accuracy at steps 0, 50, ..., 200 from the Oat training log (E1/E2: teammate's logs)."""
    K = Path("/data/sjl6932/Multitudes/out/keepdiv")
    acc = lambda f: [float(v) for v in re.findall(r"eval/math/accuracy': ([0-9.]+)", f.read_text(errors="ignore"))]
    if run == "E2":  # stopped at step 64, restarted from step 50: steps 0, 50 from the first log, 100-200 from the restart
        a, b = K / "rl_E2.log", K / "rl_E2_from50.log"
        return (acc(a)[:2] + acc(b)[1:4]) if a.exists() and b.exists() else None
    log = K / "rl_E1.log" if run == "E1" else ROOT / f"out/idea1/rl_{run}.log"
    if not log.exists():
        return None
    vals = acc(log)
    return vals[:5]  # steps 0, 50, ..., 200 (a last eval after training repeats step 200)


def fig8():
    fig, ax = plt.subplots(figsize=(F.COL_W, 2.1))
    for run in ("A", "E1", "E2", "B", "D"):
        v = math_curve(run)
        if v:
            ax.plot([50 * i for i in range(len(v))], v, color=MODELS[run][1], marker="o", ms=2.6, label=MODELS[run][0])
    ax.set_xlabel("RL step (from the SFT model)")
    ax.set_ylabel("MATH-500 accuracy")
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.yaxis.set_major_locator(F.MultipleLocator(0.04))
    ax.yaxis.set_major_formatter(F.PercentFormatter(1.0, decimals=0))
    ax.legend(fontsize=6, loc="lower right")
    F.save(fig, "fig8_training", F.COL_W)


def fig9():
    """pass@k on plain prompts, k = 1..256 (src/idea1/passk.py)."""
    sys.path.insert(0, str(ROOT / "src" / "idea1"))
    from passk import curve
    fig, ax = plt.subplots(figsize=(F.COL_W, 2.0))
    for m in ("base", "sft", "grpo", "A", "B"):
        try:
            n, d = curve(m)
        except FileNotFoundError:
            continue
        ks = sorted(d)
        ax.plot(ks, [d[k] for k in ks], color=MODELS[m][1], marker="o", ms=2.4, lw=1.2, label=f"{MODELS[m][0]}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64, 256])
    ax.set_xticklabels(["1", "4", "16", "64", "256"])
    ax.set_xlabel("$k$ (samples per problem)")
    ax.set_ylabel("pass@$k$, MATH-500")
    ax.yaxis.set_major_formatter(F.PercentFormatter(1.0, decimals=0))
    ax.legend(fontsize=6, loc="lower right")
    F.save(fig, "fig9_passk", F.COL_W)


if __name__ == "__main__":
    T = text_table()
    fig6(T)
    fig7(T)
    fig8()
    fig9()
