"""Label the strategy of every correct solution from 02, in two judge calls per solution:

1. condense: the judge rewrites the solution into the paper's strategy format (name, method summary, key steps), the
   same shape as the frontier-model outputs 01 checked it on, so 01's agreement carries over
2. code: the paper's coding prompt matches that against the problem's strategy families -> an id, novel, or uncertain

The families are all of them, s* (AoPS) and n* (found only in frontier models), so "novel" means new to both.
Only correct solutions are labeled: a wrong solution has no strategy worth counting.

    CUDA_VISIBLE_DEVICES=2,3 python src/measure/03_label.py --tags qwen2.5-14b-base qwen2.5-14b-simplerl

-> out/labels/<tag>.jsonl, one row per correct solution"""
import argparse
import time
from collections import Counter, defaultdict

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: common.py, judge.py
from common import ILL_POSED, OUT, PROC, name_process, read_jsonl, write_jsonl
from judge import CONDENSE, JUDGE, Coder, chat, make_llm, parse, ref_view

MAX_SOLUTION_CHARS = 24000  # ~6k tokens; longer solutions keep their end, where the answer is


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True, help="generation tags in out/generations/")
    ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--prompt", default="paper", choices=["paper", "reason", "strict"])
    ap.add_argument("--max-model-len", type=int, default=24576)
    ap.add_argument("--gen-dir", default="generations", help="under out/")
    ap.add_argument("--label-dir", default="labels", help="under out/")
    ap.add_argument("--reuse-dir", default=None,
                    help="under out/: copy labels for the same (problem, sample) from here and judge only the rest, "
                         "e.g. labels when labeling 02b's lenient regrade, which only adds correct solutions")
    args = ap.parse_args()
    name_process("label")

    problems = {p["problem_id"]: p for p in read_jsonl(PROC / "problems.jsonl")}
    refs_by_pid = defaultdict(list)
    for r in read_jsonl(PROC / "references.jsonl"):
        refs_by_pid[r["problem_id"]].append(ref_view(r))
    coder = Coder(refs_by_pid, args.prompt)

    items, reused = [], []
    for tag in args.tags:
        old = {}
        if args.reuse_dir and (OUT / args.reuse_dir / f"{tag}.jsonl").exists():
            old = {(r["problem_id"], r["sample"]): r for r in read_jsonl(OUT / args.reuse_dir / f"{tag}.jsonl")
                   if r["label"] != "parse_error"}
        for g in read_jsonl(OUT / args.gen_dir / f"{tag}.jsonl"):
            if g["correct"] and g["problem_id"] not in ILL_POSED:
                if (g["problem_id"], g["sample"]) in old:
                    reused.append(old[(g["problem_id"], g["sample"])])
                else:
                    items.append(g)
    print(f"{len(items)} correct solutions to judge: {dict(Counter(g['model'] for g in items))}"
          + (f", {len(reused)} labels reused from {args.reuse_dir}" if args.reuse_dir else ""))

    t0 = time.time()
    if not items:  # everything reused: no judge needed
        for tag in args.tags:
            write_jsonl(OUT / args.label_dir / f"{tag}.jsonl", [r for r in reused if r["model"] == tag])
        print("nothing to judge")
        return
    llm = make_llm(args.judge, args.max_model_len)
    condense = [[{"role": "user", "content": CONDENSE.format(
        problem=problems[g["problem_id"]]["problem"], solution=g["response"][-MAX_SOLUTION_CHARS:])}] for g in items]
    summaries = chat(llm, args.judge, condense, 700)
    t1 = time.time()

    rows, coding, coded_idx = [], [], []
    for i, (g, text) in enumerate(zip(items, summaries)):
        d = parse(text, "strategy_name")
        row = {k: g[k] for k in ("problem_id", "model", "sample")}
        row |= {"condensed": d, "condense_raw": text if d is None else "", "label": "parse_error"}
        rows.append(row)
        if d is not None:
            strategy = {"strategy_index": "1", "generated_strategy_name": d.get("strategy_name", ""),
                        "generated_method_summary": d.get("method_summary", ""),
                        "generated_key_steps": d.get("key_steps", []),
                        "generated_final_answer": d.get("final_answer", "")}
            coding.append(coder.messages(g["problem_id"], problems[g["problem_id"]]["problem"], strategy))
            coded_idx.append(i)
    codes = chat(llm, args.judge, coding, coder.max_tokens)
    t2 = time.time()
    for i, text in zip(coded_idx, codes):
        d = parse(text, "assigned_strategy_id") or {}
        rows[i] |= {"label": str(d.get("assigned_strategy_id", "parse_error")).strip(),
                    "match_confidence": d.get("strategy_match_confidence"), "judge_valid": d.get("strategy_valid"),
                    "coding_raw": text}

    rows += reused
    for tag in args.tags:
        part = [r for r in rows if r["model"] == tag]
        write_jsonl(OUT / args.label_dir / f"{tag}.jsonl", part)
        kinds = Counter("s*" if r["label"].startswith("s") and r["label"][1:].isdigit() else
                        "n*" if r["label"].startswith("n") and r["label"][1:].isdigit() else r["label"] for r in part)
        print(f"{tag}: {len(part)} labeled  {dict(kinds)}")
    print(f"condense {t1 - t0:.0f}s (incl. load), coding {t2 - t1:.0f}s, judge {args.judge} / {args.prompt}")


if __name__ == "__main__":
    main()
