"""Teammate check (Dec 7): does SFT on problems with all four strategies give more diversity than the full SFT set?
Builds two sets of the same size from data/idea1/sft.jsonl:
  sft4h.jsonl    the 317 problems with a kept solution for all 4 hints: 4 hinted + 1 unhinted example each (1,585)
  sftrand.jsonl  size-matched control: 1,268 random hinted + 317 random unhinted examples from the full set
Both are trained the same way as the full SFT (2 epochs, same settings), so the control separates
"4-strategy problems" from "less data".
  python src/ttk/sft_subset.py"""
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/idea1"
rows = [json.loads(l) for l in open(D / "sft.jsonl")]
hinted = [r for r in rows if r["hint"] != -1]
plain = [r for r in rows if r["hint"] == -1]
strats = defaultdict(set)
for r in hinted:
    strats[r["problem_id"]].add(r["strategy"])
full = {p for p, s in strats.items() if len(s) == 4}
four = [r for r in rows if r["problem_id"] in full]
rng = random.Random(0)
nh = sum(r["hint"] != -1 for r in four)
rand = rng.sample(hinted, nh) + rng.sample(plain, len(four) - nh)
for name, data in (("sft4h", four), ("sftrand", rand)):
    rng.shuffle(data)
    with open(D / f"{name}.jsonl", "w") as f:
        for r in data:
            f.write(json.dumps(r) + "\n")
    print(f"{name}: {len(data)} examples, {sum(r['hint'] != -1 for r in data)} hinted, "
          f"{len({r['problem_id'] for r in data})} problems")
