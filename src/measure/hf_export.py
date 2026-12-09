"""Build the Hugging Face dataset of Stage 2 answers and strategy labels (Dec 1).

One Parquet table, one row per sampled answer, from out/stage2/ckpt_eval/*.typed.jsonl (38 files: 7 runs incl. the base
model, steps 0-200, with and without hints), joined with the hint-blind relabels in out/stage2/ckpt_eval_blind/.
Also copies the 21-type list and the 4 hint texts, and writes a dataset card. Hand labels (out/handlabel) are NOT used.

  /data/szp6118/conda-envs/cbd/bin/python src/measure/hf_export.py      # -> out/hf_upload/
Then (after `hf auth login`):
  hf upload <user>/multitudes-strategy-labels out/hf_upload --repo-type dataset --private"""
import json
import re
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "out" / "stage2" / "ckpt_eval"
BLIND = ROOT / "out" / "stage2" / "ckpt_eval_blind"
TYPES = ROOT / "data" / "types" / "types.json"
HINTS = ROOT / "data" / "stage2" / "mindset_texts.json"
DEST = ROOT / "out" / "hf_upload"
RUN_NAMES = {"base": "base model (Qwen2.5-Math-1.5B)", "i_grpo": "GRPO",
             "ii_mindsets": "hints only (lambda 0)", "iii_novelty": "novelty only",
             "iv_full": "full (lambda 0.5)", "iv_full_l2": "full (lambda 2)",
             "iv_full_l2_blind": "full (lambda 2), hint-blind judge in the reward"}
STEM = re.compile(r"^(?P<run>.+)_s(?P<step>\d{3})_(?P<mode>plain|hints)$")

SCHEMA = pa.schema([
    ("run", pa.string()), ("run_name", pa.string()), ("step", pa.int16()), ("prompt_set", pa.string()),
    ("pid", pa.int16()), ("problem", pa.string()), ("reference_answer", pa.string()), ("sample", pa.int8()),
    ("hint", pa.int8()), ("hint_text", pa.string()), ("response", pa.string()), ("truncated", pa.bool_()),
    ("correct", pa.bool_()), ("strategy", pa.string()), ("strategy_blind", pa.string())])


def load(path):
    return [json.loads(line) for line in open(path)]


def main():
    hints = json.loads(HINTS.read_text())
    blind = {}  # (stem, pid) -> list of hint-blind labels
    for f in sorted(BLIND.glob("*.typed.jsonl")):
        for r in load(f):
            blind[(f.name.removesuffix(".typed.jsonl"), int(r["pid"]))] = r["type"]

    files = sorted(EV.glob("*.typed.jsonl"))
    cols = {name: [] for name in SCHEMA.names}
    for f in files:
        stem = f.name.removesuffix(".typed.jsonl")
        m = STEM.match(stem)
        run, step, mode = m["run"], int(m["step"]), m["mode"]
        for r in load(f):
            pid = int(r["pid"])
            bl = blind.get((stem, pid))
            for j, resp in enumerate(r["response"]):
                h = int(r["hint"][j])
                row = dict(run=run, run_name=RUN_NAMES[run], step=step, prompt_set=mode, pid=pid,
                           problem=r["problem"], reference_answer=r["answer"], sample=j, hint=h,
                           hint_text=hints[h] if h >= 0 else None, response=resp, truncated=bool(r["truncated"][j]),
                           correct=bool(r["correct"][j]), strategy=r["type"][j], strategy_blind=bl[j] if bl else None)
                for k, v in row.items():
                    cols[k].append(v)

    if DEST.exists():
        shutil.rmtree(DEST)
    (DEST / "data").mkdir(parents=True)
    table = pa.Table.from_pydict(cols, schema=SCHEMA)
    pq.write_table(table, DEST / "data" / "answers.parquet", compression="zstd", row_group_size=20000)
    shutil.copy(TYPES, DEST / "strategy_types.json")
    (DEST / "hints.json").write_text(json.dumps({str(i): t for i, t in enumerate(hints)}, indent=1) + "\n")

    n, nc = table.num_rows, sum(cols["correct"])
    nb = sum(v is not None for v in cols["strategy_blind"])
    (DEST / "README.md").write_text(CARD.format(n=n, nc=nc, nb=nb, nfiles=len(files)))
    print(f"{len(files)} files, {n} answers ({nc} correct), {nb} with hint-blind labels -> {DEST}")


CARD = """---
license: mit
language:
- en
pretty_name: Multitudes strategy labels
size_categories:
- 100K<n<1M
task_categories:
- text-generation
tags:
- math
- reasoning
- reinforcement-learning
- diversity
configs:
- config_name: default
  data_files: data/answers.parquet
---

# Multitudes: strategy labels for RL-trained math answers

Sampled answers to MATH-500 from Qwen2.5-Math-1.5B and six RL runs trained from it (Dr. GRPO, Oat-Zero recipe), each
correct answer labeled with its solution strategy (one of 21 types) by an LLM judge. Made for a study of whether RL
narrows the strategies a model uses, and whether strategy hints plus a novelty reward keep them.

{n:,} answers from {nfiles} model/step/prompt-set files; {nc:,} are correct and carry a `strategy` label.

## Runs

| `run` | what it is |
|---|---|
| `base` | Qwen2.5-Math-1.5B, no training (step 0) |
| `i_grpo` | plain Dr. GRPO |
| `ii_mindsets` | trained with the 4 strategy hints in the prompt, no novelty reward |
| `iii_novelty` | novelty reward r = c(1 + lambda * novelty), lambda 0.5, no hints |
| `iv_full` | hints + novelty reward, lambda 0.5 |
| `iv_full_l2` | hints + novelty reward, lambda 2 |
| `iv_full_l2_blind` | as `iv_full_l2`, but the reward's judge masks the hint phrases |

Steps 50, 100, 150, 200 for `prompt_set = plain` and 100, 200 for `prompt_set = hints` (plus step 0 for `base`).

## Sampling

- `plain`: 16 samples per problem, no hint (`hint = -1`).
- `hints`: 4 samples under each of the 4 hints (`hint` 0-3, text in `hint_text` and `hints.json`), appended to the
  problem on a new line.
- Prompt: the qwen_math chat template ("Please reason step by step, and put your final answer within \\boxed{{}}.").
  Temperature 1, top_p 1, at most 3000 new tokens. Graded with Oat's boxed-answer grader (`correct`).

## Columns

| column | meaning |
|---|---|
| `run`, `run_name`, `step` | which model |
| `prompt_set` | `plain` or `hints` |
| `pid`, `problem`, `reference_answer` | MATH-500 problem index, text, gold answer |
| `sample` | index of the answer among the 16 for this problem |
| `hint`, `hint_text` | hint given (-1 = none) |
| `response`, `truncated`, `correct` | the answer, whether it hit the token limit, whether it is right |
| `strategy` | strategy type from the judge (correct answers only; `null` otherwise) |
| `strategy_blind` | hint-blind relabel (see below); only for step-200 `hints` answers of `i_grpo`, `iv_full`, `iv_full_l2`, `iv_full_l2_blind`, and step-200 `plain` answers of `i_grpo` on the first 100 problems |

## Strategy labels

The judge is Qwen3.5-27B at temperature 0, shown the problem and the last part of the answer and asked for one of the
21 types in `strategy_types.json` (id, definition, signs). Labels are LLM labels, not human ones.

`strategy_blind` ({nb:,} answers) re-labels the same answers with the hints' own phrases masked out and a note to the
judge to label the method that actually produces the answer, ignoring claims. This was added after the lambda-2 model
learned to repeat its hint's wording, which the original judge partly counted as using that strategy; compare
`strategy` and `strategy_blind` on those rows before relying on hinted-strategy rates.

## Source

Problems are from MATH-500 (MATH dataset, MIT license). Answers are model outputs.
"""

if __name__ == "__main__":
    sys.exit(main())
