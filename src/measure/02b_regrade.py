"""A second, lenient grading of every generation: when a response has no \\boxed{...}, take the text after "the answer
is" / "final answer is", as SimpleRL-Zoo's parser.py does first. Their last resort, the last number in the response,
is left out: in a spot check 4 of 6 answers it added were false (a response ending "Infinitely many" graded right on
a stray 3). 04_metrics --confirm-answer catches the rest by checking the judge's condensed final answer. Base models given
the qwen-boxed prompt often end in prose ("... so there are 3190 lines."), which 02's boxed-only grading counts as
wrong: 43% of Mistral-Small-24B base and 73% of DeepSeek-Math-7B base responses have no box, against ~1% for the RL
models, so boxed-only understates exactly the base side of each pair.

Lenient = correct under 02's rule, or a stopped (not truncated) response whose stated answer is right. Every strictly correct solution stays correct, so
03 can reuse the existing labels and judge only the newly correct ones. Boxed-only stays the main result.

    python src/measure/02b_regrade.py           # every tag in out/generations/

-> out/generations_lenient/<tag>.jsonl (rows as in 02, "correct" lenient, "correct_strict" kept) and summary.md"""
import importlib.util
from collections import defaultdict

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: common.py, judge.py
from common import ILL_POSED, OUT, PROC, read_jsonl, write_jsonl

_spec = importlib.util.spec_from_file_location("gen", OUT.parent / "src" / "measure" / "02_generate.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def stated_answer(text):
    """The last \\boxed{...}, else what follows "the answer is" / "final answer is"; never a bare last number."""
    boxed = gen.last_boxed(text)
    if boxed is not None:
        return boxed
    for key in ("he answer is", "final answer is"):
        if key in text:
            return text.split(key)[-1].strip().split("\n")[0].strip().rstrip(".").strip("$: ") or None
    return None


def at_k(flags, k):
    from math import comb
    n, c = len(flags), sum(flags)
    return 1 - comb(n - c, k) / comb(n, k) if k <= n else float("nan")


def main():
    answers = {p["problem_id"]: p["answers"] for p in read_jsonl(PROC / "problems.jsonl")}
    out_dir = OUT / "generations_lenient"
    lines = ["| model | strict pass@1 | lenient pass@1 | strict pass@32 | lenient pass@32 | strict correct | "
             "lenient correct | added |", "|---|---|---|---|---|---|---|---|"]
    for path in sorted((OUT / "generations").glob("*.jsonl")):
        tag = path.stem
        rows = read_jsonl(path)
        by_pid = defaultdict(lambda: [[], []])
        for r in rows:
            strict = r["correct"]
            fallback = stated_answer(r["response"]) if r["finish_reason"] == "stop" else None
            lenient = strict or (fallback is not None and gen.grade(fallback, answers[r["problem_id"]]))
            r["correct_strict"], r["correct"] = strict, lenient
            if lenient and not strict:
                r["boxed"], r["answer_rule"] = fallback, "fallback"
            if r["problem_id"] not in ILL_POSED:
                by_pid[r["problem_id"]][0].append(strict)
                by_pid[r["problem_id"]][1].append(lenient)
        write_jsonl(out_dir / f"{tag}.jsonl", rows)
        n = len(next(iter(by_pid.values()))[0])
        s1, l1 = (sum(at_k(v[i], 1) for v in by_pid.values()) / len(by_pid) for i in (0, 1))
        sk, lk = (sum(at_k(v[i], n) for v in by_pid.values()) / len(by_pid) for i in (0, 1))
        cs, cl = (sum(sum(v[i]) for v in by_pid.values()) for i in (0, 1))
        lines.append(f"| {tag} | {s1:.3f} | {l1:.3f} | {sk:.3f} | {lk:.3f} | {cs} | {cl} | {cl - cs} |")
    report = "\n".join(lines)
    (out_dir / "summary.md").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
