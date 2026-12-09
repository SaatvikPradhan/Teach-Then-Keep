"""Stage 1 (H1) data on MATH: do strategy-type prefix tokens control which strategy the model uses?

  pool  write the problem sets, in 02_generate.py's format (problem_id, problem, answers, contest):
          data/stage1/math_train.jsonl    MATH train, levels 3-5 (the problems Oat-Zero trains RL on): sampled by
                                          Qwen2.5-Math-1.5B to build the fine-tuning set
          data/stage1/math_heldout.jsonl  200 MATH test problems, levels 3-5, none from MATH-500 (kept untouched for
                                          the Stage 2 evaluation), stratified by subject: the H1 test
  sft   build the fine-tuning sets from the type-labeled samples (07_type_judge.py): one with each solution's own
        type token, one with the tokens shuffled across solutions (the control), same solutions and token counts
        -> data/stage1/sft_real.jsonl, sft_shuffled.jsonl, sft_types.json

The proposal ran H1 on GSM8K; we use MATH instead because nearly every GSM8K solution is the same step-by-step
arithmetic (little strategy to control), and the types come from competition math.

    python src/stage1/08_stage1_data.py pool
    python src/stage1/08_stage1_data.py sft --labels out/stage1/types_train.jsonl --m 4"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: common.py, judge.py
from common import ROOT, read_jsonl, write_jsonl

S1 = ROOT / "data" / "stage1"
SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra",
            "precalculus"]
LEVELS = {"Level 3", "Level 4", "Level 5"}


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    depth = 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k]
    return None


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def pool(n_heldout, seed):
    from datasets import load_dataset
    cache = "/data/szp6118/hf_cache/datasets"
    m500 = {norm(r["problem"]) for r in load_dataset("HuggingFaceH4/MATH-500", cache_dir=cache)["test"]}
    sets = {"train": [], "test": []}
    for subj in SUBJECTS:
        d = load_dataset("EleutherAI/hendrycks_math", subj, cache_dir=cache)
        for split in sets:
            for i, r in enumerate(d[split]):
                ans = last_boxed(r["solution"])
                if r["level"] not in LEVELS or ans is None:
                    continue
                if split == "test" and norm(r["problem"]) in m500:
                    continue
                sets[split].append({"problem_id": f"{split}/{subj}/{i}", "problem": r["problem"], "answers": [ans],
                                    "contest": f"{subj} L{r['level'][-1]}", "subject": subj,
                                    "level": int(r["level"][-1]), "reference_solution": r["solution"]})
    rng = random.Random(seed)
    by_subj = defaultdict(list)
    for r in sets["test"]:
        by_subj[r["subject"]].append(r)
    total = len(sets["test"])
    held = []
    for subj, rows in sorted(by_subj.items()):
        rng.shuffle(rows)
        held += rows[:round(n_heldout * len(rows) / total)]
    write_jsonl(S1 / "math_train.jsonl", sets["train"])
    write_jsonl(S1 / "math_heldout.jsonl", held)
    print(f"train {len(sets['train'])} problems; held-out {len(held)} of {total} test L3-5 problems not in MATH-500")
    print("held-out by subject:", dict(Counter(r["subject"] for r in held)))


def sft(labels_path, m, max_per_problem_type, max_tokens, seed, given_types=None, cap_per_type=0, suffix=""):
    """Keep the m most common types among correct, type-labeled solutions (or --types); at most max_per_problem_type
    solutions per (problem, type), so a few easy problems don't dominate. The control gets the same rows with the type
    column shuffled, so token frequencies match but tokens say nothing about the solution.

    Plan B (--types, --cap-per-type, --suffix b): the first run's types were each tied to a topic (10 of 902 problems
    had two of them), so the token added nothing the problem didn't already say. With --types, rows from problems
    that have 2+ of the types come first (there the token is the only thing telling the solutions apart), then each
    type is filled up to --cap-per-type."""
    rng = random.Random(seed)
    types = json.loads((ROOT / "data" / "types" / "types.json").read_text())["types"]
    rows = [r for r in read_jsonl(labels_path) if r.get("type") not in (None, "invalid", "parse_error")
            and r["n_tokens"] <= max_tokens]
    count = Counter(r["type"] for r in rows)
    keep = given_types or [t for t, _ in count.most_common() if t not in ("direct_computation", "brute_force")][:m]
    rng.shuffle(rows)
    has = defaultdict(set)
    for r in rows:
        if r["type"] in keep:
            has[r["problem_id"]].add(r["type"])
    if given_types:
        rows.sort(key=lambda r: len(has[r["problem_id"]]) < 2)  # stable: contrast problems first, still shuffled
    picked, seen, per_type = [], Counter(), Counter()
    for r in rows:
        if (r["type"] in keep and seen[(r["problem_id"], r["type"])] < max_per_problem_type
                and (not cap_per_type or per_type[r["type"]] < cap_per_type)):
            seen[(r["problem_id"], r["type"])] += 1
            per_type[r["type"]] += 1
            picked.append(r)
    tokens = {t: f"<|mindset_{i}|>" for i, t in enumerate(keep)}
    real = [{"problem_id": r["problem_id"], "problem": r["problem"], "response": r["response"], "type": r["type"],
             "token": tokens[r["type"]]} for r in picked]
    shuffled_types = [r["type"] for r in real]
    rng.shuffle(shuffled_types)
    shuffled = [dict(r, type=t, token=tokens[t]) for r, t in zip(real, shuffled_types)]
    write_jsonl(S1 / f"sft_real{suffix}.jsonl", real)
    write_jsonl(S1 / f"sft_shuffled{suffix}.jsonl", shuffled)
    meta = {"types": keep, "tokens": tokens, "type_info": {t["id"]: t for t in types if t["id"] in keep},
            "counts": dict(Counter(r["type"] for r in real)), "n": len(real),
            "problems": len({r["problem_id"] for r in real}),
            "problems_with_2plus_types": sum(1 for p, c in Counter(
                p for p, _ in {(r["problem_id"], r["type"]) for r in real}).items() if c >= 2)}
    (S1 / f"sft_types{suffix}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print("all types among correct solutions:", dict(count.most_common()))
    print(json.dumps({k: meta[k] for k in ("types", "counts", "n", "problems", "problems_with_2plus_types")}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pool", "sft"])
    ap.add_argument("--n-heldout", type=int, default=200)
    ap.add_argument("--labels", default=str(ROOT / "out" / "stage1" / "types_train.jsonl"))
    ap.add_argument("--m", type=int, default=4, help="number of types (prefix tokens)")
    ap.add_argument("--max-per-problem-type", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=2048, help="drop longer solutions from the fine-tuning set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--types", help="comma-separated type ids, instead of the m most common (Plan B)")
    ap.add_argument("--cap-per-type", type=int, default=0)
    ap.add_argument("--suffix", default="", help="output names sft_real<suffix>.jsonl etc.")
    args = ap.parse_args()
    if args.cmd == "pool":
        pool(args.n_heldout, args.seed)
    else:
        sft(args.labels, args.m, args.max_per_problem_type, args.max_tokens, args.seed,
            args.types.split(",") if args.types else None, args.cap_per_type, args.suffix)


if __name__ == "__main__":
    main()
