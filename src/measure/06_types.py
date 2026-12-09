"""Roadmap t29: group the 269 Beyond Accuracy reference strategies into shared strategy types. Benchmark labels are per
problem (s1 on one problem means nothing on another), so mindsets need types that recur across problems. The types are
the Stage 1 prefix vocabulary and the labels the type judge (07_type_judge.py) assigns.

  propose  the judge model (thinking on) reads all 269 strategies (name + method summary) and proposes ~20 types,
           each a critical reasoning move, plus catch-alls for plain computation and brute force
           -> data/types/types_draft.json
  assign   each strategy gets one type, twice, with the type list in opposite orders; how often the two passes agree
           says how clear-cut the types are -> data/types/assign.jsonl, out/types/review.md

The types are meant to be hand-reviewed: assign copies the draft to data/types/types.json the first time, and every
later step reads types.json, so edits there win.

    CUDA_VISIBLE_DEVICES=0 python src/measure/06_types.py propose
    CUDA_VISIBLE_DEVICES=0 python src/measure/06_types.py assign"""
import argparse
import json
import shutil
from collections import Counter, defaultdict

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: common.py, judge.py
from common import OUT, PROC, ROOT, name_process, read_jsonl, write_jsonl
from judge import STRATEGY_DEFINITION, make_llm, parse, type_list

JUDGE = "/data/szp6118/hf_cache/Qwen3.5-27B"
TYPES_DIR = ROOT / "data" / "types"

PROPOSE = """Below are {n} solution strategies for {p} competition math problems (AMC 10/12 and AIME), collected from human solutions (AoPS) and frontier models. Each line is: id | strategy name | method summary.

Design a list of shared STRATEGY TYPES that recur across problems. They will be used as "mindsets": a short instruction placed before a new math problem (MATH-dataset level: algebra, counting and probability, geometry, number theory, intermediate algebra, precalculus) that tells a model which kind of approach to take, and as labels for which approach a finished solution used.

{definition}

Requirements:
- 16 to 24 types. Each type is a critical reasoning move, not a topic. "Geometry" is a topic; "place the figure in a coordinate system and compute" is a type.
- Each type must work as an instruction before solving ("Solve this by ..."), be recognizable in a finished solution, and apply to problems from more than one topic where possible.
- Make the types as mutually exclusive as you can: the main move of a solution should fit exactly one type.
- Together the types should cover nearly all strategies below. Include "direct_computation" (computes step by step, no key move beyond a standard formula) and "brute_force" (lists or checks all cases, by hand or with code, without a deeper idea).
- For each type give: id (short snake_case), name (2 to 5 words), definition (one sentence), instruction (one sentence starting with "Solve this by"), signs (what it looks like in a solution, one sentence), example_ids (3 to 6 ids from the list).

Return ONLY a JSON object: {{"types": [{{"id": "...", "name": "...", "definition": "...", "instruction": "...", "signs": "...", "example_ids": ["..."]}}]}}

Strategies:
{lines}
"""

ASSIGN = """Strategy types:
{types}

Here is one solution strategy for a competition math problem.

Problem: {problem}

Strategy name: {name}
Method summary: {summary}
Key steps: {steps}

{definition}

Which ONE strategy type is this strategy's critical reasoning move? Pick the type whose move makes the problem solvable, not one that matches a minor step. Return ONLY JSON: {{"type_id": "<one id from the list>", "fit": "good" | "partial" | "poor"}}"""


def load_strategies():
    problems = {p["problem_id"]: p for p in read_jsonl(PROC / "problems.jsonl")}
    refs = read_jsonl(PROC / "references.jsonl")
    for r in refs:
        r["key"] = f"{r['problem_id']}/{r['strategy_id']}"
        r["problem"] = problems[r["problem_id"]]["problem"]
    return refs


def propose(llm, seed):
    from vllm import SamplingParams
    refs = load_strategies()
    lines = "\n".join(f"{r['key']} | {r['strategy_name']} | {' '.join(r['method_summary'].split())[:300]}" for r in refs)
    prompt = PROPOSE.format(n=len(refs), p=len({r["problem_id"] for r in refs}), definition=STRATEGY_DEFINITION,
                            lines=lines)
    for attempt in range(3):  # thinking runs can end without the JSON; resample
        out = llm.chat([[{"role": "user", "content": prompt}]],
                       SamplingParams(temperature=0.6, top_p=0.95, max_tokens=24000, seed=seed + attempt),
                       chat_template_kwargs={"enable_thinking": True})[0].outputs[0].text
        d = parse(out.split("</think>")[-1], "types")
        if d and isinstance(d["types"], list) and len(d["types"]) >= 10:
            break
        print(f"attempt {attempt}: no usable JSON ({len(out)} chars)")
    else:
        raise SystemExit("no type list after 3 attempts")
    TYPES_DIR.mkdir(parents=True, exist_ok=True)
    (TYPES_DIR / "types_draft.json").write_text(json.dumps(d, ensure_ascii=False, indent=2))
    (OUT / "types").mkdir(parents=True, exist_ok=True)
    (OUT / "types" / "propose_raw.txt").write_text(out)
    for t in d["types"]:
        print(f"{t['id']:<28} {t['name']}")
    print(f"{len(d['types'])} types -> {TYPES_DIR / 'types_draft.json'}")


def assign(llm):
    from vllm import SamplingParams
    if not (TYPES_DIR / "types.json").exists():
        shutil.copy(TYPES_DIR / "types_draft.json", TYPES_DIR / "types.json")
    types = json.loads((TYPES_DIR / "types.json").read_text())["types"]
    ids = {t["id"] for t in types}
    refs = load_strategies()
    passes = {}
    for name, order in (("a", types), ("b", types[::-1])):
        tl = type_list(order)
        prompts = [[{"role": "user", "content": ASSIGN.format(
            types=tl, problem=r["problem"], name=r["strategy_name"], summary=r["method_summary"],
            steps=r["key_steps"], definition=STRATEGY_DEFINITION)}] for r in refs]
        outs = llm.chat(prompts, SamplingParams(temperature=0.0, max_tokens=80),
                        chat_template_kwargs={"enable_thinking": False})
        passes[name] = [parse(o.outputs[0].text, "type_id") or {} for o in outs]

    rows = []
    for r, a, b in zip(refs, passes["a"], passes["b"]):
        ta, tb = str(a.get("type_id", "")).strip(), str(b.get("type_id", "")).strip()
        rows.append({"key": r["key"], "problem_id": r["problem_id"], "strategy_id": r["strategy_id"],
                     "source": r["source"], "strategy_name": r["strategy_name"],
                     "type": ta if ta in ids else "invalid", "type_b": tb if tb in ids else "invalid",
                     "fit": a.get("fit"), "fit_b": b.get("fit")})
    write_jsonl(TYPES_DIR / "assign.jsonl", rows)

    agree = sum(r["type"] == r["type_b"] for r in rows)
    count = Counter(r["type"] for r in rows)
    probs = defaultdict(set)
    for r in rows:
        probs[r["type"]].add(r["problem_id"])
    lines = ["# Strategy types: draft for review", "",
             f"{len(types)} types; {len(rows)} strategies assigned twice (type list in opposite orders), "
             f"same type both times for {agree}/{len(rows)} ({agree / len(rows):.0%}).", "",
             "| Type | Strategies | Problems | Same both passes | Poor fit |", "|---|---:|---:|---:|---:|"]
    for t in types + [{"id": "invalid", "name": "(no valid type)"}]:
        mine = [r for r in rows if r["type"] == t["id"]]
        if not mine and t["id"] == "invalid":
            continue
        lines.append(f"| {t['id']} | {len(mine)} | {len(probs[t['id']])} | {sum(r['type'] == r['type_b'] for r in mine)} "
                     f"| {sum(r['fit'] == 'poor' for r in mine)} |")
    lines += ["", "## Types and example strategies", ""]
    for t in types:
        mine = [r for r in rows if r["type"] == t["id"]]
        lines += [f"**{t['id']}: {t['name']}** ({len(mine)}). {t['definition']}", f"Instruction: {t['instruction']}", ""]
        lines += [f"- {r['key']}: {r['strategy_name']}" for r in mine[:8]] + [""]
    lines += ["## Strategies the two passes put in different types", ""]
    lines += [f"- {r['key']}: {r['strategy_name']} ({r['type']} / {r['type_b']})" for r in rows if r["type"] != r["type_b"]]
    (OUT / "types").mkdir(parents=True, exist_ok=True)
    (OUT / "types" / "review.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:len(types) + 8]))
    print(f"-> {TYPES_DIR / 'assign.jsonl'}, {OUT / 'types' / 'review.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["propose", "assign", "both"])
    ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    name_process(f"types-{args.cmd}")
    llm = make_llm(args.judge, 65536)
    if args.cmd in ("propose", "both"):
        propose(llm, args.seed)
    if args.cmd in ("assign", "both"):
        assign(llm)


if __name__ == "__main__":
    main()
