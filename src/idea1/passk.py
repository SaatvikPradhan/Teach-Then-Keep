"""pass@k on MATH-500 plain prompts (unbiased estimator, Chen et al. 2021).
Pools out/idea1/eval/{m}_text_plain.jsonl (seed 0) with out/idea1/passk/{m}_plain_seed*.jsonl (seeds 1-15, 16 each).
  python src/idea1/passk.py [models]   -> markdown table on stdout"""
import glob, json, sys
from math import comb
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def load(m):
    files = [ROOT / f"out/idea1/eval/{m}_text_plain.jsonl"] + sorted(glob.glob(str(ROOT / f"out/idea1/passk/{m}_plain_seed*.jsonl")))
    c = {}
    for f in files:
        for line in open(f):
            r = json.loads(line)
            c.setdefault(r["pid"], []).extend(r["correct"])
    return c


def pass_at(n, c, k):
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)


def curve(m):
    """(n samples per problem, {k: pass@k in [0, 1]})."""
    c = load(m)
    n = min(len(v) for v in c.values())
    return n, {k: float(np.mean([pass_at(n, sum(v[:n]), k) for v in c.values()])) for k in KS if k <= n}


if __name__ == "__main__":
    rows = {m: curve(m) for m in (sys.argv[1:] or ["base", "sft", "grpo", "A", "B"])}
    allk = sorted({k for _, d in rows.values() for k in d})
    print("| model | n | " + " | ".join(f"pass@{k}" for k in allk) + " |")
    print("|---|---|" + "---|" * len(allk))
    for m, (n, d) in rows.items():
        print(f"| {m} | {n} | " + " | ".join(f"{100 * d[k]:.1f}" if k in d else "" for k in allk) + " |")
