"""Why does RL narrow strategies? Analysis of the existing Stage 2 labels (Dec 2; no GPU, no new judging).

Uses the judge-labeled MATH-500 answers without hints (out/stage2/ckpt_eval/*_plain.typed.jsonl) and MATH-500's
subject and level (data/stage2/math500_meta.jsonl). Questions:
  A. which strategies survive: type shares among correct answers, base vs GRPO step 200
  B. sharpening: does GRPO move toward the base model's own most common strategy on each problem? does it add types
     the base never used on that problem, or drop ones it did?
  C. when: differ and accuracy over GRPO's checkpoints
  D. where: differ by MATH subject and level, base vs GRPO, with paired bootstrap CIs
  E. difficulty: narrowing by how often the base model solves the problem
differ = share of pairs of correct answers to the same problem whose types differ (unbiased for any number of correct
answers >= 2, so a model that solves a problem more often is not favored).

  python src/mindset/why.py      # -> out/stage2/why.md, out/stage2/why.json (read by src/plots/figures.py fig5)"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ckpt_eval import EV, S2, boot_ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
META = {r["pid"]: r for r in map(json.loads, open(ROOT / "data" / "stage2" / "math500_meta.jsonl"))}
OUT_MD, OUT_JSON = S2 / "why.md", S2 / "why.json"
STEPS = [0, 50, 100, 150, 200]
SUBJECTS = ["Prealgebra", "Algebra", "Number Theory", "Counting & Probability", "Geometry", "Intermediate Algebra",
            "Precalculus"]


def load(stem):
    rows = sorted(map(json.loads, open(EV / f"{stem}.typed.jsonl")), key=lambda r: r["pid"])
    return [[t for c, t in zip(r["correct"], r["type"]) if c and t and t != "judge_error"] for r in rows]


def pair_counts(labels):
    n = len(labels)
    same = sum(c * (c - 1) // 2 for c in Counter(labels).values())
    return n * (n - 1) // 2, n * (n - 1) // 2 - same


def differ(probs, idx=None):
    idx = range(len(probs)) if idx is None else idx
    p = d = 0
    for i in idx:
        a, b = pair_counts(probs[i])
        p, d = p + a, d + b
    return d / max(p, 1)


def delta_ci(x, y, idx):
    """differ(y) - differ(x) over problems idx, with a paired bootstrap CI."""
    idx = np.asarray(idx)
    est = differ(y, idx) - differ(x, idx)
    lo, hi = boot_ci(lambda b: differ(y, idx[b]) - differ(x, idx[b]), len(idx))
    return est, lo, hi


def main():
    base, grpo = load("base_s000_plain"), load("i_grpo_s200_plain")
    n = len(base)
    res, L = {}, ["# Why does RL narrow strategies? (Dec 2)", "",
                  "MATH-500 without hints, 16 samples per problem, judge-labeled correct answers "
                  "(out/stage2/ckpt_eval). Base = Qwen2.5-Math-1.5B, GRPO = plain Dr. GRPO at step 200. "
                  "differ = share of pairs of correct answers to the same problem whose types differ. "
                  "CIs: 95% paired bootstrap over problems.", ""]

    # A. which strategies survive
    cb, cg = Counter(t for p in base for t in p), Counter(t for p in grpo for t in p)
    nb, ng = sum(cb.values()), sum(cg.values())
    types = sorted(set(cb) | set(cg), key=lambda t: -(cb[t] / nb + cg[t] / ng))
    res["shares"] = {t: [cb[t] / nb, cg[t] / ng] for t in types}
    L += ["## A. Which strategies survive", "", f"Correct answers: base {nb}, GRPO {ng}.", "",
          "| type | base | GRPO | change | GRPO / base |", "|---|---|---|---|---|"]
    for t in types[:12]:
        b, g = cb[t] / nb, cg[t] / ng
        L.append(f"| {t} | {b:.1%} | {g:.1%} | {g - b:+.1%} | {g / b if b else float('inf'):.2f} |")
    L.append("")

    # B. sharpening toward the base model's own majority
    both = [i for i in range(n) if len(base[i]) >= 2 and len(grpo[i]) >= 2]
    maj_b, maj_g, same_major, new_g, drop_b = [], [], 0, [], []
    for i in both:
        top, k = Counter(base[i]).most_common(1)[0]
        maj_b.append(k / len(base[i]))
        maj_g.append(grpo[i].count(top) / len(grpo[i]))
        same_major += Counter(grpo[i]).most_common(1)[0][0] == top
        new_g.append(np.mean([t not in base[i] for t in grpo[i]]))
        drop_b.append(np.mean([t not in grpo[i] for t in base[i]]))
    maj_b, maj_g = np.array(maj_b), np.array(maj_g)
    lo, hi = boot_ci(lambda b: maj_g[b].mean() - maj_b[b].mean(), len(both))
    multi = [j for j, i in enumerate(both) if len(set(base[i])) >= 2]
    m4 = np.array([j for j, i in enumerate(both) if len(base[i]) >= 4])
    m4m = np.array([j for j, i in enumerate(both) if len(base[i]) >= 4 and len(set(base[i])) >= 2])
    lo4, hi4 = boot_ci(lambda b: maj_g[m4[b]].mean() - maj_b[m4[b]].mean(), len(m4))
    lom, him = boot_ci(lambda b: maj_g[m4m[b]].mean() - maj_b[m4m[b]].mean(), len(m4m))
    res["sharpen4"] = dict(problems=len(m4), base=float(maj_b[m4].mean()), grpo=float(maj_g[m4].mean()), ci=[lo4, hi4],
                           multi=len(m4m), multi_base=float(maj_b[m4m].mean()), multi_grpo=float(maj_g[m4m].mean()),
                           multi_ci=[lom, him])
    res["sharpen"] = dict(problems=len(both), base_major=maj_b.mean(), grpo_on_base_major=maj_g.mean(), ci=[lo, hi],
                          same_major=same_major / len(both), grpo_new=float(np.mean(new_g)),
                          base_dropped=float(np.mean(drop_b)), multi=len(multi),
                          multi_base_major=float(maj_b[multi].mean()), multi_grpo=float(maj_g[multi].mean()))
    L += ["## B. Sharpening toward the base model's own most common strategy", "",
          f"Problems where both models have 2+ correct answers: {len(both)}.", "",
          f"- The base model's most common type on a problem covers {maj_b.mean():.1%} of its correct answers; GRPO "
          f"gives that same type to {maj_g.mean():.1%} of its correct answers ({maj_g.mean() - maj_b.mean():+.1%} "
          f"[{lo:+.1%}, {hi:+.1%}]).",
          f"- On the {len(multi)} problems where the base model used 2+ types: {maj_b[multi].mean():.1%} -> "
          f"{maj_g[multi].mean():.1%}.",
          f"- Problems where the base has 4+ correct answers ({len(m4)}): {maj_b[m4].mean():.1%} -> {maj_g[m4].mean():.1%} "
          f"({maj_g[m4].mean() - maj_b[m4].mean():+.1%} [{lo4:+.1%}, {hi4:+.1%}]); of those, the {len(m4m)} where the base "
          f"used 2+ types: {maj_b[m4m].mean():.1%} -> {maj_g[m4m].mean():.1%} ({maj_g[m4m].mean() - maj_b[m4m].mean():+.1%} "
          f"[{lom:+.1%}, {him:+.1%}]).",
          f"- GRPO's most common type is the base model's most common type on {same_major / len(both):.1%} of problems.",
          f"- GRPO answers with a type the base never used on that problem: {np.mean(new_g):.1%}. Base answers with a "
          f"type GRPO never used on that problem: {np.mean(drop_b):.1%} (GRPO has more correct answers per problem, "
          "so it has more chances to show a type; the second number is the conservative one).", ""]

    # C. when
    L += ["## C. When: GRPO over training", "", "| step | accuracy | differ | share of the drop so far |",
          "|---|---|---|---|"]
    traj = []
    d0 = differ(base)
    d200 = differ(grpo)
    for s in STEPS:
        stem = "base_s000_plain" if s == 0 else f"i_grpo_s{s:03d}_plain"
        rows = list(map(json.loads, open(EV / f"{stem}.typed.jsonl")))
        acc = np.mean([c for r in rows for c in r["correct"]])
        d = differ(load(stem))
        traj.append([s, acc, d])
        L.append(f"| {s} | {acc:.1%} | {d:.3f} | {(d0 - d) / (d0 - d200):.0%} |")
    res["traj"] = traj
    L.append("")

    # D. where: subject and level
    L += ["## D. Where: by subject and level", "", "| group | problems | base differ | GRPO differ | change [95% CI] |",
          "|---|---|---|---|---|"]
    res["subject"], res["level"] = {}, {}
    est, lo, hi = delta_ci(base, grpo, list(range(n)))
    res["all"] = dict(n=n, base=differ(base), grpo=differ(grpo), d=est, ci=[lo, hi])
    L.append(f"| all | {n} | {differ(base):.3f} | {differ(grpo):.3f} | {est:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    for key, groups in (("subject", SUBJECTS), ("level", [1, 2, 3, 4, 5])):
        for g in groups:
            idx = [i for i in range(n) if META[i][key] == g]
            est, lo, hi = delta_ci(base, grpo, idx)
            res[key][str(g)] = dict(n=len(idx), base=differ(base, idx), grpo=differ(grpo, idx), d=est, ci=[lo, hi])
            L.append(f"| {key} {g} | {len(idx)} | {differ(base, idx):.3f} | {differ(grpo, idx):.3f} | "
                     f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    L.append("")

    # E. difficulty: how often the base model solves the problem
    rows = list(map(json.loads, open(EV / "base_s000_plain.typed.jsonl")))
    rate = np.array([np.mean(r["correct"]) for r in sorted(rows, key=lambda r: r["pid"])])
    bins = [("rarely solved (base < 25%)", rate < 0.25), ("sometimes (25-75%)", (rate >= 0.25) & (rate < 0.75)),
            ("usually (>= 75%)", rate >= 0.75)]
    L += ["## E. By how often the base model solves the problem", "",
          "| problems | n | base differ | GRPO differ | change [95% CI] |", "|---|---|---|---|---|"]
    res["difficulty"] = {}
    for name, mask in bins:
        idx = list(np.where(mask)[0])
        est, lo, hi = delta_ci(base, grpo, idx)
        res["difficulty"][name] = dict(n=len(idx), base=differ(base, idx), grpo=differ(grpo, idx), d=est, ci=[lo, hi])
        L.append(f"| {name} | {len(idx)} | {differ(base, idx):.3f} | {differ(grpo, idx):.3f} | "
                 f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    L.append("")
    OUT_MD.write_text("\n".join(L) + "\n")
    OUT_JSON.write_text(json.dumps(res, indent=1))
    print(OUT_MD.read_text())


if __name__ == "__main__":
    main()
