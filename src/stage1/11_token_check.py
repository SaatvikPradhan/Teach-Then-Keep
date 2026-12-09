"""Stage 1 quick check: does a fine-tuned model's prefix token carry the strategy? Takes correct held-out solutions the
base model wrote with no prefix (out/stage1/h1/types_base-none.jsonl), keeps those whose judged type is one of the
fine-tuning types, and scores each solution's likelihood after each of the 4 tokens. If the token means its type, the
solution is most likely after its own type's token. Minutes instead of the ~1.5 h generate-and-judge test, and it
doesn't depend on the model choosing to follow the token.

    CUDA_VISIBLE_DEVICES=0 python src/stage1/11_token_check.py --model out/stage1/sft_real_c --meta data/stage1/sft_typesc.json"""
import argparse
import json
import random
from collections import defaultdict

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: common.py, judge.py
from common import OUT, ROOT, name_process, read_jsonl

TEMPLATE = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n{problem}\nPlease reason step by step, and put your final answer within "
            "\\boxed{{}}.<|im_end|>\n<|im_start|>assistant\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--per-type", type=int, default=100)
    ap.add_argument("--out", default=None)
    ap.add_argument("--source", choices=["heldout", "train"], default="heldout",
                    help="train: the model's own fine-tuning examples (--train-data), from problems with 2+ types")
    ap.add_argument("--train-data", default=str(ROOT / "data" / "stage1" / "sft_realb.jsonl"))
    ap.add_argument("--first", type=int, default=64, help="also report the gap over the first N response tokens")
    args = ap.parse_args()
    name_process("tokcheck")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    meta = json.loads(open(args.meta).read())
    types = meta["types"]
    probs = {r["problem_id"]: r["problem"] for r in read_jsonl(ROOT / "data" / "stage1" / "math_heldout.jsonl")}
    if args.source == "heldout":
        rows = [r for r in read_jsonl(OUT / "stage1" / "h1" / "types_base-none.jsonl") if r["type"] in types]
    else:
        rows = read_jsonl(args.train_data)
        nt = defaultdict(set)
        for r in rows:
            nt[r["problem_id"]].add(r["type"])
        rows = [r for r in rows if len(nt[r["problem_id"]]) >= 2]
    rng = random.Random(0)
    rng.shuffle(rows)
    seen, picked = defaultdict(int), []
    for r in rows:
        if seen[r["type"]] < args.per_type:
            seen[r["type"]] += 1
            picked.append(r)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    nll = []  # per row: mean NLL per response token after each type's token
    with torch.no_grad():
        for r in picked:
            resp = tok.encode(r["response"], add_special_tokens=False)
            batch = [tok.encode(TEMPLATE.format(problem=r.get("problem") or probs[r["problem_id"]]) + meta["tokens"][t],
                                add_special_tokens=False) for t in types]
            p = len(batch[0])
            ids = torch.tensor([b + resp for b in batch]).cuda()
            logits = model(input_ids=ids).logits[:, p - 1:-1].float()
            lp = torch.log_softmax(logits, -1).gather(-1, ids[:, p:, None])[..., 0]
            nll.append(((-lp.mean(1)).tolist(), (-lp[:, :args.first].mean(1)).tolist()))
    lines = [f"# token check ({args.source}): {args.model} ({len(picked)} correct base-model solutions, judged type in {types})", ""]
    gaps, hits, early = defaultdict(list), defaultdict(list), defaultdict(list)
    for r, (v, f) in zip(picked, nll):
        k = types.index(r["type"])
        others = [v[j] for j in range(len(types)) if j != k]
        gaps[r["type"]].append(sum(others) / len(others) - v[k])
        hits[r["type"]].append(min(range(len(types)), key=lambda j: v[j]) == k)
        fo = [f[j] for j in range(len(types)) if j != k]
        early[r["type"]].append(sum(fo) / len(fo) - f[k])
    allg = [g for t in types for g in gaps[t]]
    allh = [h for t in types for h in hits[t]]
    alle = [g for t in types for g in early[t]]
    lines += [f"| type | n | NLL gap (other tokens minus own, per token) | gap, first {args.first} tokens | own token most likely |",
              "|---|---:|---:|---:|---:|"]
    for t in types:
        lines.append(f"| {t} | {len(gaps[t])} | {sum(gaps[t]) / len(gaps[t]):+.4f} | {sum(early[t]) / len(early[t]):+.4f} | "
                     f"{sum(hits[t]) / len(hits[t]):.0%} |")
    lines.append(f"| all | {len(allg)} | {sum(allg) / len(allg):+.4f} | {sum(alle) / len(alle):+.4f} | "
                 f"{sum(allh) / len(allh):.0%} (chance {1 / len(types):.0%}) |")
    print("\n".join(lines))
    if args.out:
        open(args.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
