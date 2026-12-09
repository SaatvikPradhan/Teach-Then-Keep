"""Base vs RL: accuracy and strategy diversity on the Beyond Accuracy problems, from 02's grades and 03's labels.

Per problem, from n = 32 samples, c of them correct, each correct one labeled with a strategy (03):
  pass@k       chance that k random samples include a correct one (unbiased estimator, Chen et al. 2021)
  strategies@k expected number of distinct correct strategies among k random samples; the strategy analogue of
               pass@k, sum over strategies s of 1 - C(n - n_s, k) / C(n, k)
  AoPS@32      distinct AoPS (s*) families found in all 32
  top share    the most common strategy's share of the labeled correct solutions (1.0 = full collapse)
  rarefied     expected distinct strategies in m correct solutions, m = the smaller of the two models' counts, so a
               model is not credited with more strategies just for having more correct solutions
"novel" counts as one strategy (a lower bound); "uncertain" and parse errors count as none.
Differences are RL minus base, with 95% bootstrap intervals over problems (paired).

    python src/measure/04_metrics.py            # every pair whose generations and labels exist
    python src/measure/04_metrics.py --gen-dir generations_lenient --label-dir labels_lenient --out-dir metrics_lenient
-> out/metrics/<pair>.md, .json (curves), _per_problem.csv"""
import argparse
import json
from collections import Counter, defaultdict
from math import comb

import numpy as np
import pandas as pd

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: common.py, judge.py
from common import ILL_POSED, OUT, PROC, read_jsonl

GEN_DIR, LABEL_DIR = OUT / "generations", OUT / "labels"  # main() may point these elsewhere
CONFIRM = False  # --confirm-answer

PAIRS = [
    ("14b", "Qwen2.5-14B", "qwen2.5-14b-base", "SimpleRL-Zoo", "qwen2.5-14b-simplerl"),
    ("math-1.5b", "Qwen2.5-Math-1.5B", "qwen2.5-math-1.5b-base", "Oat-Zero", "qwen2.5-math-1.5b-oatzero"),
    ("math-7b-simplerl", "Qwen2.5-Math-7B", "qwen2.5-math-7b-base", "SimpleRL-Zoo", "qwen2.5-math-7b-simplerl"),
    ("math-7b-oatzero", "Qwen2.5-Math-7B", "qwen2.5-math-7b-base", "Oat-Zero", "qwen2.5-math-7b-oatzero"),
    # Nov 13: the rest of SimpleRL-Zoo's released models (scripts/measure/zoo.sh); the first two and qwen 0.5B/1.5B use abel
    ("llama-8b", "Llama-3.1-8B", "llama3.1-8b-base", "SimpleRL-Zoo", "llama3.1-8b-simplerl"),
    ("mistral-7b", "Mistral-7B-v0.1", "mistral-7b-base", "SimpleRL-Zoo", "mistral-7b-simplerl"),
    ("deepseek-math-7b", "DeepSeek-Math-7B", "deepseek-math-7b-base", "SimpleRL-Zoo", "deepseek-math-7b-simplerl"),
    ("mistral-24b", "Mistral-Small-24B", "mistral-24b-base", "SimpleRL-Zoo", "mistral-24b-simplerl"),
    ("qwen-0.5b", "Qwen2.5-0.5B", "qwen2.5-0.5b-base", "SimpleRL-Zoo", "qwen2.5-0.5b-simplerl"),
    ("qwen-1.5b", "Qwen2.5-1.5B", "qwen2.5-1.5b-base", "SimpleRL-Zoo", "qwen2.5-1.5b-simplerl"),
    ("qwen-7b", "Qwen2.5-7B", "qwen2.5-7b-base", "SimpleRL-Zoo", "qwen2.5-7b-simplerl"),
    ("qwen-32b", "Qwen2.5-32B", "qwen2.5-32b-base", "SimpleRL-Zoo", "qwen2.5-32b-simplerl"),
]
KS = [1, 2, 4, 8, 16, 32]


def at_k(n, counts, k):
    """Expected number of the given groups (sizes `counts`, out of n items) hit by k items drawn without replacement."""
    if k > n:
        return float("nan")
    return sum(1 - comb(n - c, k) / comb(n, k) for c in counts if c > 0)


def is_strategy(label):
    return label == "novel" or (len(label) > 1 and label[0] in "sn" and label[1:].isdigit())


def confirmed(label_row, answers):
    """The judge's condensed final answer for this solution matches the gold answer. Catches solutions graded correct
    on a stray number (abel's last-number fallback: "a minimum of 8 turns (3+4+1) ... all the 4 squares" -> 4)."""
    fa = str(((label_row or {}).get("condensed") or {}).get("final_answer") or "").strip().strip("$").strip()
    if not fa:
        return False
    import importlib.util
    if "gen" not in confirmed.__dict__:
        spec = importlib.util.spec_from_file_location("gen", OUT.parent / "src" / "measure" / "02_generate.py")
        confirmed.gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(confirmed.gen)
    return confirmed.gen.grade(confirmed.gen.last_boxed(fa) or fa, answers)


def per_problem(tag, problems):
    gens = defaultdict(list)
    for g in read_jsonl(GEN_DIR / f"{tag}.jsonl"):
        gens[g["problem_id"]].append(g)
    label_rows = {(r["problem_id"], r["sample"]): r for r in read_jsonl(LABEL_DIR / f"{tag}.jsonl")}
    labels = {k: r["label"] for k, r in label_rows.items()}
    if CONFIRM:  # keep a correct solution only if the judge read the same final answer in it
        for pid, samples in gens.items():
            for g in samples:
                if g["correct"] and pid in problems:
                    g["correct"] = confirmed(label_rows.get((pid, g["sample"])), problems[pid]["answers"])
    rows = []
    for pid, p in problems.items():
        samples = gens[pid]
        n, c = len(samples), sum(g["correct"] for g in samples)
        strat = Counter(labels.get((pid, g["sample"]), "missing") for g in samples if g["correct"])
        known = {s: k for s, k in strat.items() if is_strategy(s)}
        row = {"problem_id": pid, "domain": p["domain"], "contest": p["contest"], "n": n, "correct": c,
               "labeled": sum(known.values()), "unlabeled": c - sum(known.values()), "counts": known,
               "aops32": sum(1 for s in known if s.startswith("s")),
               "top_share": max(known.values()) / sum(known.values()) if sum(known.values()) >= 2 else np.nan}
        for k in KS:
            row[f"pass@{k}"] = at_k(n, [c], k)
            row[f"strategies@{k}"] = at_k(n, list(known.values()), k)
        rows.append(row)
    return pd.DataFrame(rows).set_index("problem_id")


def boot_diff(a, b, reps=2000, seed=0):
    """Mean of b - a over problems where both are defined, with a 95% bootstrap interval."""
    d = (b - a).dropna().to_numpy()
    if len(d) == 0:
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(reps, len(d))).mean(axis=1)
    return d.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), len(d)


def main():
    global GEN_DIR, LABEL_DIR, CONFIRM
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", default="generations", help="under out/; generations_lenient for 02b's regrade")
    ap.add_argument("--label-dir", default="labels")
    ap.add_argument("--out-dir", default="metrics")
    ap.add_argument("--confirm-answer", action="store_true",
                    help="count a solution as correct only if the judge's condensed final answer matches the gold one")
    args = ap.parse_args()
    GEN_DIR, LABEL_DIR, CONFIRM = OUT / args.gen_dir, OUT / args.label_dir, args.confirm_answer
    problems = {p["problem_id"]: p for p in read_jsonl(PROC / "problems.jsonl") if p["problem_id"] not in ILL_POSED}
    out_dir = OUT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for pair, base_name, base_tag, rl_name, rl_tag in PAIRS:
        need = [d / f"{t}.jsonl" for d in (GEN_DIR, LABEL_DIR) for t in (base_tag, rl_tag)]
        if not all(f.exists() for f in need):
            print(f"{pair}: skipped, missing {[str(f) for f in need if not f.exists()]}")
            continue
        A, B = per_problem(base_tag, problems), per_problem(rl_tag, problems)

        # rarefied diversity at the same number of correct solutions per problem
        for pid in A.index:
            m = min(A.at[pid, "labeled"], B.at[pid, "labeled"])
            for D in (A, B):
                counts = list(D.at[pid, "counts"].values())
                D.at[pid, "rarefied"] = at_k(sum(counts), counts, m) if m >= 2 else np.nan
            A.at[pid, "rarefied_m"] = B.at[pid, "rarefied_m"] = m

        lines = [f"# {base_name} vs {rl_name}", "",
                 f"{len(problems)} problems scored, {int(A.n.iloc[0])} samples each. Base `{base_tag}`, RL `{rl_tag}`.", "",
                 "| metric | base | RL | RL - base [95% CI] | problems |", "|---|---|---|---|---|"]
        metrics = [f"pass@{k}" for k in KS] + [f"strategies@{k}" for k in KS] + ["aops32", "top_share", "rarefied"]
        summary = {}
        for mname in metrics:
            a, b = A[mname].astype(float), B[mname].astype(float)
            both = a.notna() & b.notna()
            d, lo, hi, npair = boot_diff(a[both], b[both])
            summary[mname] = {"base": a[both].mean(), "rl": b[both].mean(), "diff": d, "lo": lo, "hi": hi, "n": npair}
            lines.append(f"| {mname} | {a[both].mean():.3f} | {b[both].mean():.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {npair} |")
        lines += ["", f"Correct solutions: base {int(A.correct.sum())}, RL {int(B.correct.sum())}. "
                      f"Without a strategy label (uncertain, parse error): base {int(A.unlabeled.sum())}, RL {int(B.unlabeled.sum())}.",
                  f"'novel' share of labeled: base {sum(c.get('novel', 0) for c in A.counts) / max(1, A.labeled.sum()):.1%}, "
                  f"RL {sum(c.get('novel', 0) for c in B.counts) / max(1, B.labeled.sum()):.1%}.", "",
                  "## By domain (pass@32 and strategies@32)", "", "| domain | problems | base pass@32 | RL pass@32 | base strategies@32 | RL strategies@32 |",
                  "|---|---|---|---|---|---|"]
        for dom, ga in A.groupby("domain"):
            gb = B.loc[ga.index]
            lines.append(f"| {dom} | {len(ga)} | {ga['pass@32'].mean():.2f} | {gb['pass@32'].mean():.2f} | "
                         f"{ga['strategies@32'].mean():.2f} | {gb['strategies@32'].mean():.2f} |")
        (out_dir / f"{pair}.md").write_text("\n".join(lines) + "\n")
        json.dump({"pair": pair, "base": base_name, "rl": rl_name, "ks": KS, "summary": summary,
                   "curves": {side: {m: [float(D[f"{m}@{k}"].mean()) for k in KS] for m in ("pass", "strategies")}
                              for side, D in (("base", A), ("rl", B))}},
                  open(out_dir / f"{pair}.json", "w"), indent=2, default=float)
        pd.concat({"base": A.drop(columns="counts"), "rl": B.drop(columns="counts")}, axis=1).to_csv(out_dir / f"{pair}_per_problem.csv")
        print("\n".join(lines[:4 + 2 + len(metrics)]))
        print()


if __name__ == "__main__":
    main()
