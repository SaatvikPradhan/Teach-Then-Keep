"""Can our local judge code strategies the way Beyond Accuracy's coders did? It codes every frontier-model strategy
in gold_coding.jsonl against the problem's AoPS families (s* only, as the paper's coders saw them), with the paper's
own prompt and 4-shot examples, and we compare with the final labels.

The bar: the paper's two AI coders agreed at kappa 0.805 on strategy id; humans agreed with them at 0.793.
Problems used in the 4-shot examples are left out of the score.

    CUDA_VISIBLE_DEVICES=2,3 python src/measure/01_judge_check.py                   # all 882 scored rows, paper prompt
    CUDA_VISIBLE_DEVICES=2,3 python src/measure/01_judge_check.py --prompt reason   # judge may reason before the JSON
    CUDA_VISIBLE_DEVICES=2 python src/measure/01_judge_check.py --limit 40          # smoke test on one GPU

-> out/judge_check/<judge>-<prompt>.txt (agreement, kappa) and .jsonl (every coding, raw output kept)"""
import argparse
import time
from collections import defaultdict

import pandas as pd
from sklearn.metrics import cohen_kappa_score

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: common.py, judge.py
from common import OUT, PROC, name_process, read_jsonl, write_jsonl
from judge import JUDGE, Coder, chat, make_llm, parse, ref_view, strategy_view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--prompt", default="paper", choices=["paper", "reason", "strict"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=20480)  # longest prompt is ~16.7k tokens
    args = ap.parse_args()
    tag = f"{args.judge.rstrip('/').split('/')[-1]}-{args.prompt}"
    name_process(f"judge-check-{tag}")

    problems = {p["problem_id"]: p for p in read_jsonl(PROC / "problems.jsonl")}
    refs_by_pid = defaultdict(list)
    for r in read_jsonl(PROC / "references.jsonl"):
        if r["source"] == "aops":
            refs_by_pid[r["problem_id"]].append(ref_view(r))
    coder = Coder(refs_by_pid, args.prompt)
    held_out = {e["problem_id"] for e in coder.examples}
    rows = [g for g in read_jsonl(PROC / "gold_coding.jsonl") if g["problem_id"] not in held_out]
    if args.limit:
        rows = rows[:: max(1, len(rows) // args.limit)][: args.limit]
    prompts = [coder.messages(g["problem_id"], problems[g["problem_id"]]["problem"], strategy_view(g)) for g in rows]

    t0 = time.time()
    llm = make_llm(args.judge, args.max_model_len)
    t1 = time.time()
    texts = chat(llm, args.judge, prompts, coder.max_tokens)
    t2 = time.time()

    results = []
    for g, text in zip(rows, texts):
        d = parse(text, "assigned_strategy_id") or {}
        results.append(g | {"judge_label": str(d.get("assigned_strategy_id", "parse_error")).strip(),
                            "judge_valid": d.get("strategy_valid"), "judge_raw": text})
    out_dir = OUT / "judge_check"
    write_jsonl(out_dir / f"{tag}.jsonl", results)

    df = pd.DataFrame(results)
    lines = [f"judge {tag}: {len(df)} rows, {df.problem_id.nunique()} problems (left out: {sorted(held_out)})",
             f"load {t1 - t0:.0f}s, coding {t2 - t1:.0f}s ({len(df) / (t2 - t1):.1f} rows/s)",
             f"parse errors {int((df.judge_label == 'parse_error').sum())}"]
    for name, part in [("all", df), ("AI-agreed gold", df[df.label_source == "ai_agreement"]),
                       ("human-adjudicated gold", df[df.label_source == "human"])]:
        if len(part):
            acc = (part.judge_label == part.gold_label).mean()
            kappa = cohen_kappa_score(part.gold_label, part.judge_label)
            lines.append(f"{name:24s} n={len(part):4d}  agreement {acc:.3f}  kappa {kappa:.3f}")
    nov, known = df[df.gold_label == "novel"], df[df.gold_label != "novel"]
    lines.append(f"gold novel n={len(nov)}: judge says novel {(nov.judge_label == 'novel').mean():.3f}; "
                 f"gold s* n={len(known)}: judge says novel {(known.judge_label == 'novel').mean():.3f}")
    lines.append(f"judge picks s1 {(df.judge_label == 's1').mean():.3f} of the time; gold is s1 {(df.gold_label == 's1').mean():.3f}")
    report = "\n".join(lines)
    (out_dir / f"{tag}.txt").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
