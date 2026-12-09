"""Stage 2 pilot: do the mindsets drift onto different strategy types as RL goes on? Reads the judged groups that
train_mindset.py logs (types_actor*.jsonl: one row per problem per step, with each rollout's mindset, correctness and
type) and reports, per block of steps:
  - accuracy per mindset, and distinct types among a problem's correct answers;
  - cross - same: among pairs of correct, typed answers to the same problem, how much more often two answers from
    different mindsets differ in type than two answers from the same mindset. If the mindset changes nothing this is
    0 (the pairs are exchangeable); 95% bootstrap CI over problems.
Also each mindset's type mix in the first and the last block.

    python src/mindset/pilot_separation.py out/stage2/pilot/debug_* --block 10   -> out/stage2/pilot_separation.md"""
import argparse
import glob
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT, ROOT  # noqa: E402


def pair_counts(row, ids):
    """(cross pairs, cross differing, same pairs, same differing) for one problem's group."""
    ok = [j for j, t in enumerate(row["type"]) if row["correct"][j] and t in ids]
    c = cd = s = sd = 0
    for x, a in enumerate(ok):
        for b in ok[x + 1:]:
            diff = row["type"][a] != row["type"][b]
            if row["mindset"][a] == row["mindset"][b]:
                s, sd = s + 1, sd + diff
            else:
                c, cd = c + 1, cd + diff
    return c, cd, s, sd


def cross_minus_same(counts):
    c, cd, s, sd = np.sum(counts, axis=0)
    return (cd / c if c else np.nan) - (sd / s if s else np.nan), cd / max(c, 1), sd / max(s, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default=str(OUT / "stage2" / "pilot_separation.md"))
    args = ap.parse_args()
    ids = {t["id"] for t in json.loads((ROOT / "data" / "types" / "types.json").read_text())["types"]}
    rows = [json.loads(l) for f in sorted(glob.glob(f"{args.run_dir}/types_actor*.jsonl")) for l in open(f)]
    M = max(max(r["mindset"]) for r in rows) + 1
    blocks = defaultdict(list)
    for r in rows:
        blocks[r["step"] // args.block].append(r)
    rng = random.Random(0)
    lines = [f"# Stage 2 pilot: do the mindsets separate?", "",
             f"{len(rows)} problem groups, {M} mindsets, steps {min(r['step'] for r in rows)}-{max(r['step'] for r in rows)}. "
             "Pairs = two correct answers to the same problem that the judge typed. cross - same = how much more often two "
             "answers from different mindsets differ in type than two from the same mindset (0 = the mindset changes nothing).", "",
             "| steps | problems | accuracy per mindset | types per problem | differ, cross | differ, same | cross - same [95% CI] |",
             "|---|---|---|---|---|---|---|"]
    for b in sorted(blocks):
        rs = blocks[b]
        acc = [np.mean([c for r in rs for c, m in zip(r["correct"], r["mindset"]) if m == k]) for k in range(M)]
        tpp = np.mean([len({t for t, c in zip(r["type"], r["correct"]) if c and t in ids}) for r in rs])
        counts = [pair_counts(r, ids) for r in rs]
        est, cr, sr = cross_minus_same(counts)
        boot = sorted(cross_minus_same([counts[rng.randrange(len(counts))] for _ in counts])[0] for _ in range(args.boot))
        lo, hi = boot[int(0.025 * args.boot)], boot[int(0.975 * args.boot)]
        steps = f"{b * args.block}-{b * args.block + args.block - 1}"
        lines.append(f"| {steps} | {len(rs)} | {' / '.join(f'{a:.0%}' for a in acc)} | {tpp:.2f} | {cr:.3f} | {sr:.3f} | "
                     f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    for name, b in (("first", min(blocks)), ("last", max(blocks))):
        lines += ["", f"## Type mix per mindset, {name} block (steps {b * args.block}-{b * args.block + args.block - 1})", "",
                  "| mindset | correct typed | top types |", "|---|---|---|"]
        for k in range(M):
            cnt = Counter(t for r in blocks[b] for t, c, m in zip(r["type"], r["correct"], r["mindset"])
                          if m == k and c and t in ids)
            n = sum(cnt.values())
            top = ", ".join(f"{t} {v / n:.0%}" for t, v in cnt.most_common(4)) if n else "-"
            lines.append(f"| {k} | {n} | {top} |")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
