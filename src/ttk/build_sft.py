"""Idea 1, step 3a (Dec 3): build the SFT set from the kept multi-strategy solutions (out/idea1/judged.jsonl, step 2).

Each example uses the same prompt the RL runs and the evaluation use: Oat's qwen_math template, with the strategy hint
(the i-th line of data/stage2/mindset_texts.json) added at the end of the user turn, exactly as train_mindset.py's
--mindset_form text does. Hint i belongs to strategy STRATS[i]. The response is a kept solution (correct, and the
hint-blind judge agrees it uses the requested strategy).

  hint examples:    every (problem, strategy) with a kept solution, up to --per-pair solutions each
  no-hint examples: one kept solution per problem (strategy picked at random), with no hint, so the model still solves
                    unhinted prompts (plain evaluation, RL run A) and picks a strategy itself

  python src/ttk/build_sft.py            -> data/idea1/sft.jsonl, data/idea1/sft_stats.md"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JUDGED = ROOT / "out/idea1/judged.jsonl"
GEN = ROOT / "out/idea1/multistrat.jsonl"
TEXTS = ROOT / "data/stage2/mindset_texts.json"
OUT = ROOT / "data/idea1/sft.jsonl"
STATS = ROOT / "data/idea1/sft_stats.md"
STRATS = ["direct_computation", "brute_force", "coordinate_geometry", "casework_enumeration"]  # = hint order
HEAD = ("<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n"
        "<|im_start|>user\n")
TAIL = "<|im_end|>\n<|im_start|>assistant\n"


def prompt(problem, hint=None):
    """Oat's qwen_math template, hint at the end of the user turn (train_mindset.py with_mindset, ckpt_eval template)."""
    return HEAD + problem + ("\n" + hint if hint else "") + TAIL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-pair", type=int, default=1, help="kept solutions per (problem, strategy)")
    ap.add_argument("--no-hint", type=int, default=1, help="no-hint examples per problem")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--optc", action="store_true", help="Option C (Dec 12): per-problem types from out/optc, hint = the "
                    "type's instruction from data/types/types.json; writes data/optc/sft.jsonl")
    a = ap.parse_args()
    global GEN, JUDGED, OUT, STATS, STRATS
    rng = random.Random(a.seed)
    if a.optc:
        types = json.load(open(ROOT / "data/types/types.json"))["types"]
        STRATS = [t["id"] for t in types]
        texts = [t["instruction"] for t in types]
        GEN, JUDGED = ROOT / "out/optc/multistrat.jsonl", ROOT / "out/optc/judged.jsonl"
        OUT, STATS = ROOT / "data/optc/sft.jsonl", ROOT / "data/optc/sft_stats.md"
    else:
        texts = json.loads(TEXTS.read_text())
    assert len(texts) == len(STRATS)
    problem = {}
    for l in open(GEN):
        r = json.loads(l)
        problem[r["problem_id"]] = r["problem"]
    kept = defaultdict(list)  # (pid, strategy) -> solutions
    for l in open(JUDGED):
        x = json.loads(l)
        if x["kept"]:
            kept[(x["problem_id"], x["strategy"])].append(x["response"].strip())

    ex, by_pid = [], defaultdict(list)
    for (pid, s), sols in kept.items():
        rng.shuffle(sols)
        for sol in sols[: a.per_pair]:
            ex.append({"problem_id": pid, "strategy": s, "hint": STRATS.index(s),
                       "prompt": prompt(problem[pid], texts[STRATS.index(s)]), "response": sol})
        by_pid[pid].append((s, sols[0]))
    for pid, opts in by_pid.items():
        for s, sol in rng.sample(opts, min(a.no_hint, len(opts))):
            ex.append({"problem_id": pid, "strategy": s, "hint": -1, "prompt": prompt(problem[pid]), "response": sol})
    rng.shuffle(ex)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for e in ex:
            f.write(json.dumps(e) + "\n")

    hinted = Counter(e["strategy"] for e in ex if e["hint"] >= 0)
    unhinted = Counter(e["strategy"] for e in ex if e["hint"] < 0)
    hist = Counter(len(v) for v in by_pid.values())
    L = ["# Idea 1 SFT set", "", f"{len(ex)} examples from {len(by_pid)} problems "
         f"({sum(hinted.values())} with a hint, {sum(unhinted.values())} without).", "",
         "| strategy | with hint | without hint (strategy the solution uses) |", "|---|---|---|"]
    L += [f"| {s} | {hinted[s]} | {unhinted[s]} |" for s in STRATS if hinted[s] or unhinted[s]]
    L += ["", "Problems by number of confirmed strategies: " + ", ".join(f"{k}: {hist[k]}" for k in sorted(hist))]
    STATS.write_text("\n".join(L) + "\n")
    print(STATS.read_text())


if __name__ == "__main__":
    main()
