"""Beyond Accuracy (Yang et al. 2026, arXiv 2605.09292) -> three files in data/processed/:

problems.jsonl     the 80 AMC/AIME problems with their accepted answers
references.jsonl   strategy families per problem: s* from AoPS solutions, n* found only in frontier-model outputs
gold_coding.jsonl  frontier-model strategies with their final labels (AI-agreed or human-adjudicated);
                   01 checks our judge against these

Answers come from the single-run file's gold_final_answer, because the inventory's final_answer went through
Excel and has dates in it ("3/4" became "4-Mar")."""
import re
from collections import Counter

import pandas as pd

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: common.py, judge.py
from common import PROC, RAW, write_jsonl


def read(rel):
    df = pd.read_csv(RAW / rel, low_memory=False)
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    return df


def text(v):
    return "" if pd.isna(v) else str(v).strip()


def answers_of(gold):
    """'$2^{38}$ or $4^{19}$' -> both forms, so the grader can accept either."""
    return [a.strip() for a in re.split(r"\s+or\s+", gold) if a.strip()]


def main():
    single = read("full80_prompt_single_accuracy_labels/single_run_correctness_by_problem_model.csv")
    gold = single.groupby("problem_id").gold_final_answer.agg(lambda x: sorted({text(v) for v in x}))
    assert gold.map(len).eq(1).all(), "a problem with two different gold answers"
    gold = gold.str[0]

    problems = []
    for _, r in read("evaluation_metadata/Problems80.csv").iterrows():
        pid = text(r.Problem_ID)
        problems.append({
            "problem_id": pid,
            "problem": text(r.Problem),
            "domain": text(r.Domain),
            "contest": re.search(r"AIME|AMC1[02]", pid).group(0),
            "gold": gold[pid],
            "answers": answers_of(gold[pid]),
        })
    pids = {p["problem_id"] for p in problems}
    assert len(pids) == 80

    refs = []
    for _, r in read("strategy_inventory/complete_strategy_families_AoPS_LLM.csv").iterrows():
        pid, sid = text(r.Problem_ID), text(r.Strategy_ID)
        refs.append({
            "problem_id": pid,
            "strategy_id": sid,
            "source": "aops" if sid.startswith("s") else "model",
            "strategy_name": text(r.strategy_name),
            "method_summary": text(r.method_summary),
            "key_steps": text(r.key_steps),
            "final_answer": gold[pid],
            "equivalent_notes": text(r.equivalent_notes),
            "coding_scope_note": text(r.coding_scope_note),
        })
    assert {r["problem_id"] for r in refs} == pids, "a problem without strategy families"

    annotated = read("full80_prompt_multi_annotation/Full80_valid_correct_strategies_annotated.csv")
    coded = []
    for _, r in annotated.iterrows():
        label = text(r.final_assigned_strategy_id)
        if not label:
            continue
        coded.append({
            "problem_id": text(r.problem_id),
            "model": text(r.generated_model_id),
            "strategy_index": text(r.strategy_index),
            "generated_strategy_name": text(r.generated_strategy_name),
            "generated_method_summary": text(r.generated_method_summary),
            "generated_key_steps": text(r.generated_key_steps),
            "generated_final_answer": text(r.generated_final_answer),
            # the paper's coders saw only the s* families, so every n* was "novel" when it was coded
            "gold_label": label if label.startswith("s") else "novel",
            "gold_distinct_id": text(r.final_distinct_strategy_id),
            "gold_valid": int(r.final_strategy_valid),
            "gold_correct": int(r.final_result_correct),
            "label_source": text(r.final_assigned_strategy_source),
        })

    write_jsonl(PROC / "problems.jsonl", problems)
    write_jsonl(PROC / "references.jsonl", refs)
    write_jsonl(PROC / "gold_coding.jsonl", coded)
    print(f"problems   {len(problems)}  {dict(Counter(p['contest'] for p in problems))}")
    print(f"references {len(refs)}  {dict(Counter(r['source'] for r in refs))}")
    print(f"gold       {len(coded)} of {len(annotated)} (the rest have no final label)"
          f"  novel {sum(c['gold_label'] == 'novel' for c in coded)}"
          f"  human-adjudicated {sum(c['label_source'] == 'human' for c in coded)}")
    print(f"-> {PROC}")


if __name__ == "__main__":
    main()
