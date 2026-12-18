"""Build data_release/ (the data submitted with the code): training data and every labeled MATH-500 answer set.

  python src/release/make_release.py

Reads data/ and out/ (local, not tracked) and writes gzipped JSON lines; see data_release/README.md for the fields."""
import gzip
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "out/idea1/eval"
GPT = ROOT / "out/idea1/gpt_judge/gpt-6-luna_masked/labels.jsonl"
OUT = ROOT / "data_release"

# Model codes in out/ -> names used in the paper.
MODELS = {
    "base": "base", "grpo": "grpo_from_base", "sft": "sft_teach",
    "A": "sft_grpo_seed1", "A2": "sft_grpo_seed2", "B": "ours_keep",
    "C": "hints_only_seed1", "C2": "hints_only_seed2",
    "UL": "unlikeliness", "OB": "outcome_exploration",
    "mix25": "interp_0.25", "mix50": "interp_0.50", "mix75": "interp_0.75", "E1": "grpo_kl",
}


def lines(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def write(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path.relative_to(ROOT)}: {len(recs)} records, {path.stat().st_size / 1e6:.1f} MB")


def main():
    gpt = {}
    for r in lines(GPT):
        gpt[(r["model"], r["i"], r["j"])] = r["type"]
    for code, name in MODELS.items():
        plain = EV / f"{code}_text_plain.blind.jsonl"
        if not plain.exists():
            print("skip", code)
            continue
        order = [r["pid"] for r in lines(EV / f"{code}_text_plain.jsonl")]
        row = {pid: i for i, pid in enumerate(order)}
        recs = []
        for r in lines(plain):
            i = row[r["pid"]]
            recs.append({"pid": r["pid"], "problem": r["problem"], "answer": r["answer"], "responses": r["response"],
                         "truncated": r["truncated"], "correct": r["correct"], "type_qwen": r["type"],
                         "type_gpt": [gpt.get((code, i, j)) if c else None for j, c in enumerate(r["correct"])]})
        write(OUT / "math500" / f"{name}.plain.jsonl.gz", recs)
        hints = EV / f"{code}_text_hints.blind.jsonl"
        if hints.exists():
            write(OUT / "math500" / f"{name}.hints.jsonl.gz",
                  [{"pid": r["pid"], "problem": r["problem"], "answer": r["answer"], "hint": r["hint"],
                    "responses": r["response"], "truncated": r["truncated"], "correct": r["correct"],
                    "type_qwen": r["type"]} for r in lines(hints)])
    write(OUT / "teach/sft_4_strategies.jsonl.gz", lines(ROOT / "data/idea1/sft.jsonl"))
    write(OUT / "teach/math_train_problems.jsonl.gz", lines(ROOT / "data/stage1/math_train.jsonl"))
    for f in ["data/types/types.json", "data/stage2/mindset_texts.json"]:
        shutil.copy(ROOT / f, OUT / Path(f).name)


if __name__ == "__main__":
    main()
