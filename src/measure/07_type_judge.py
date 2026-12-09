"""Label solutions with the shared strategy types from 06_types.py (data/types/types.json), one judge call each
(Qwen3.5-27B, greedy, thinking off; prompt in judge.TYPE_PROMPT). Only correct solutions are labeled.

  label     any generation file -> one row per correct solution with its type (and problem, response, n_tokens, so
            08_stage1_data.py sft can build the fine-tuning set from it); --shard i/n splits it over GPUs
  validate  a consistency check on Beyond Accuracy: for correct solutions the earlier judge matched to a reference
            strategy (labels128), the type of that reference (06 assign) should be the type this judge picks reading
            the solution itself. Reports agreement and Cohen's kappa.

    CUDA_VISIBLE_DEVICES=1 python src/measure/07_type_judge.py label --gens out/stage1/gen/math15-train.jsonl \\
        --problems data/stage1/math_train.jsonl --out out/stage1/types_train.jsonl --shard 0/4
    CUDA_VISIBLE_DEVICES=1 python src/measure/07_type_judge.py validate --n 600"""
import argparse
import json
import random
import time
from collections import Counter

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: common.py, judge.py
from common import ILL_POSED, OUT, PROC, ROOT, name_process, read_jsonl, write_jsonl
from judge import chat, make_llm, parse_type, type_messages

JUDGE = "/data/szp6118/hf_cache/Qwen3.5-27B"
VALIDATE_MODELS = ["qwen2.5-math-1.5b-base", "qwen2.5-math-1.5b-oatzero", "qwen2.5-math-7b-base",
                   "qwen2.5-math-7b-oatzero", "qwen2.5-7b-base", "qwen2.5-14b-base", "qwen2.5-32b-base"]


def load_types():
    return json.loads((ROOT / "data" / "types" / "types.json").read_text())["types"]


def run(llm, judge, types, items):
    ids = {t["id"] for t in types}
    msgs = [type_messages(types, it["problem"], it["response"]) for it in items]
    outs = chat(llm, judge, msgs, 80)
    for it, text in zip(items, outs):
        it["type"], it["fit"] = parse_type(text, ids)
        if it["type"] in ("invalid", "parse_error"):
            it["type_raw"] = text
    return items


def label(args, llm, types):
    problems = {p["problem_id"]: p for p in read_jsonl(args.problems)}
    i, n = map(int, args.shard.split("/"))
    gens = [g for g in read_jsonl(args.gens) if g["correct"]][i::n]
    items = [{"problem_id": g["problem_id"], "model": g.get("model"), "sample": g["sample"],
              "prefix": g.get("prefix"), "problem": problems[g["problem_id"]]["problem"], "response": g["response"],
              "n_tokens": g.get("n_tokens")} for g in gens]
    t0 = time.time()
    run(llm, args.judge, types, items)
    write_jsonl(args.out, items)
    print(f"{len(items)} correct solutions typed in {time.time() - t0:.0f}s -> {args.out}")
    print(dict(Counter(it["type"] for it in items).most_common()))


def cohen(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def validate(args, llm, types):
    assign = {(r["problem_id"], r["strategy_id"]): r["type"] for r in read_jsonl(ROOT / "data" / "types" / "assign.jsonl")}
    problems = {p["problem_id"]: p for p in read_jsonl(PROC / "problems.jsonl")}
    pool = []
    for m in VALIDATE_MODELS:
        gen = {(r["problem_id"], r["sample"]): r for r in read_jsonl(OUT / "generations128" / f"{m}.jsonl")}
        for r in read_jsonl(OUT / "labels128" / f"{m}.jsonl"):
            key = (r["problem_id"], r.get("label"))
            if r["problem_id"] in ILL_POSED or key not in assign or assign[key] == "invalid":
                continue
            g = gen[(r["problem_id"], r["sample"])]
            pool.append({"problem_id": r["problem_id"], "model": m, "sample": r["sample"], "ref_label": r["label"],
                         "ref_type": assign[key], "problem": problems[r["problem_id"]]["problem"],
                         "response": g["response"]})
    random.Random(0).shuffle(pool)
    items = run(llm, args.judge, types, pool[:args.n])
    ok = [it for it in items if it["type"] not in ("invalid", "parse_error")]
    agree = sum(it["type"] == it["ref_type"] for it in ok)
    out = OUT / "stage1" / "type_validate.jsonl"
    write_jsonl(out, items)
    lines = [f"Type judge vs the type of the matched reference strategy, {len(ok)} Beyond Accuracy solutions "
             f"({len(items) - len(ok)} unparsed)",
             f"agreement {agree}/{len(ok)} = {agree / len(ok):.1%}, Cohen's kappa "
             f"{cohen([it['type'] for it in ok], [it['ref_type'] for it in ok]):.3f}", "",
             "per reference type: n, agree"]
    for t, c in Counter(it["ref_type"] for it in ok).most_common():
        lines.append(f"  {t:<28} {c:4d}  {sum(it['type'] == t for it in ok if it['ref_type'] == t) / c:.0%}")
    conf = Counter((it["ref_type"], it["type"]) for it in ok if it["type"] != it["ref_type"])
    lines += ["", "most common confusions (reference type -> judge type):"]
    lines += [f"  {a} -> {b}: {c}" for (a, b), c in conf.most_common(12)]
    (OUT / "stage1" / "type_validate.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["label", "validate"])
    ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--gens")
    ap.add_argument("--problems")
    ap.add_argument("--out")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--n", type=int, default=600)
    args = ap.parse_args()
    name_process(f"type-{args.cmd}")
    types = load_types()
    llm = make_llm(args.judge, 16384)
    label(args, llm, types) if args.cmd == "label" else validate(args, llm, types)


if __name__ == "__main__":
    main()
