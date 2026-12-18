"""Sample k solutions per Beyond Accuracy problem from one policy model and grade them with math-verify.

A base model and its RL version get the same prompt, written out as raw text so both see identical tokens: the
template the RL model was trained with, from SimpleRL-Zoo's eval code (examples/simplelr_math_eval/utils.py in
hkust-nlp/simpleRL-reason, branch v1). Their paper (2503.18892) used the simpler "abel" prompt for the weak
instruction followers (Llama-3.1-8B, Mistral-v0.1-7B, Qwen2.5-0.5B/1.5B) and "qwen-boxed" for every other model.
Stop strings and the un-boxed answer fallback follow their math_eval.py and parser.py.
Sampling follows their eval: temperature 1.0, top_p 0.95.

    CUDA_VISIBLE_DEVICES=2 python src/measure/02_generate.py --model Qwen/Qwen2.5-14B --tag qwen2.5-14b-base
    CUDA_VISIBLE_DEVICES=2 python src/measure/02_generate.py --model mistralai/Mistral-7B-v0.1 --tag mistral-7b-base --template abel
    CUDA_VISIBLE_DEVICES=2 python src/measure/02_generate.py --model /data/szp6118/models/Qwen2.5-Math-1.5B --tag smoke --limit 3 --n 4

-> out/generations/<tag>.jsonl, one row per sample, and <tag>.txt, the accuracy summary.
More samples for a model already run: --n 96 --seed 1 --sample-offset 32 --gen-dir generations_x96 (scripts/measure/s128.sh).
Another problem set (Stage 1 MATH pools from 08_stage1_data.py), split over GPUs:
    --problems data/stage1/math_train.jsonl --shard 0/4 --gen-dir stage1/gen --tag math15-train-s0"""
import argparse
import os
import re
import time
from collections import defaultdict

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: common.py, judge.py
from common import ILL_POSED, OUT, PROC, name_process, read_jsonl, write_jsonl

TEMPLATES = {
    "qwen-boxed": ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                   "<|im_start|>user\n{problem}\nPlease reason step by step, and put your final answer within "
                   "\\boxed{{}}.<|im_end|>\n<|im_start|>assistant\n"),
    "abel": "Question:\n{problem}\nAnswer:\nLet's think step by step.\n",
    # our own runs (Stage 2, idea 1): the prompt they were trained and tested on MATH-500 with (ckpt_eval.py template())
    "qwen-math": ("<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
                  "<|im_start|>user\n{problem}<|im_end|>\n<|im_start|>assistant\n"),
}
# Qwen models end on a special token, which these never match; non-Qwen models given qwen-boxed write <|im_end|> as
# plain text, and abel base models go on to invent the next "Question:"
_STOP = ["</s>", "<|im_end|>", "<|endoftext|>"]
STOPS = {"qwen-boxed": _STOP, "qwen-math": _STOP, "abel": _STOP + ["Question:", "Answer:"]}


def last_boxed(text):
    """Contents of the last \\boxed{...}, braces balanced; None if there is none."""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


ROUNDTRIP = "Hello world,\n let's compute $\\frac{1}{2}$ now."


def working_tokenizer(model, tag):
    """None if the model's own tokenizer survives an encode/decode roundtrip, else the path of a fixed copy.
    transformers 5 loads some byte-level BPE tokenizers whose config says LlamaTokenizer (DeepSeek-Math, SimpleRL-Zoo's
    Mistral-Small-24B) as sentencepiece ones, which drop every space; their own tokenizer.json, loaded as a plain
    PreTrainedTokenizerFast, is right."""
    import json
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    def ok(tok):
        return tok.decode(tok.encode(ROUNDTRIP, add_special_tokens=False)) == ROUNDTRIP
    try:
        if ok(AutoTokenizer.from_pretrained(model)):
            return None
    except Exception:
        pass
    if os.path.isdir(model):
        get = lambda f: os.path.join(model, f)
    else:
        from huggingface_hub import hf_hub_download
        get = lambda f: hf_hub_download(model, f)
    cfg = json.load(open(get("tokenizer_config.json")))
    special = {k: (v["content"] if isinstance(v, dict) else v) for k in ("bos_token", "eos_token", "unk_token", "pad_token")
               if (v := cfg.get(k))}
    tok = PreTrainedTokenizerFast(tokenizer_file=get("tokenizer.json"), **special)
    out = OUT / "tokenizers" / tag
    tok.save_pretrained(out)
    assert ok(tok) and ok(AutoTokenizer.from_pretrained(out)), f"no working tokenizer for {model}"
    print(f"tokenizer: {model}'s own fails the roundtrip, using {out}")
    return str(out)


def extract_answer(text, template):
    """The model's final answer: the last \\boxed{...}; under abel, which never asks for a box, SimpleRL-Zoo's
    fallbacks in their order: text after "the answer is", then after "final answer is", then the last number."""
    boxed = last_boxed(text)
    if boxed is not None or template != "abel":
        return boxed
    for key in ("he answer is", "final answer is"):
        if key in text:
            ans = text.split(key)[-1].strip().split("\n")[0].strip().rstrip(".").strip("$: ")
            return ans or None
    nums = re.findall(r"-?\d*\.?\d+", text.replace(",", ""))
    return nums[-1] if nums else None


def grade(boxed, answers):
    from math_verify import parse, verify
    if boxed is None:
        return False
    pred = parse(f"$\\boxed{{{boxed}}}$")
    for a in answers:
        gold = parse(a if "$" in a else f"${a}$")
        try:
            if verify(gold, pred):
                return True
        except Exception:
            continue
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF id or local path")
    ap.add_argument("--tag", required=True, help="output name, e.g. qwen2.5-14b-base")
    ap.add_argument("--n", type=int, default=32, help="samples per problem")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--limit", type=int, default=None, help="first N problems only (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample-offset", type=int, default=0,
                    help="number samples from here, so extra samples (another seed) can be added to an earlier run")
    ap.add_argument("--gen-dir", default="generations", help="under out/")
    ap.add_argument("--template", default="qwen-boxed", choices=sorted(TEMPLATES),
                    help="the prompt the RL model was trained with; its base model must get the same one")
    ap.add_argument("--problems", default=str(PROC / "problems.jsonl"),
                    help="jsonl with problem_id, problem, answers, contest (default: the Beyond Accuracy problems)")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th problem starting at i, to split a set over GPUs")
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer dir to use instead of the model's own: transformers 5 loads DeepSeek's byte-level "
                         "tokenizer as a LlamaTokenizer, which drops every space (see scripts/measure/zoo_deepseek.sh)")
    args = ap.parse_args()
    name_process(f"gen-{args.tag}")

    i, n = map(int, args.shard.split("/"))
    problems = read_jsonl(args.problems)[i::n][: args.limit]
    prompts = [TEMPLATES[args.template].format(problem=p["problem"]) for p in problems]

    from vllm import LLM, SamplingParams
    tp = len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(","))
    t0 = time.time()
    tokenizer = args.tokenizer or working_tokenizer(args.model, args.tag)
    llm = LLM(args.model, tokenizer=tokenizer, dtype="bfloat16", max_model_len=args.max_tokens + 1024,
              gpu_memory_utilization=0.9, tensor_parallel_size=tp, seed=args.seed)
    t1 = time.time()
    outs = llm.generate(prompts, SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p,
                                                max_tokens=args.max_tokens, seed=args.seed,
                                                stop=STOPS[args.template]))
    t2 = time.time()

    rows = []
    for p, o in zip(problems, outs):
        for i, c in enumerate(o.outputs):
            boxed = extract_answer(c.text, args.template)  # kept as "boxed" so earlier files read the same
            rows.append({
                "problem_id": p["problem_id"], "model": args.tag, "sample": args.sample_offset + i, "template": args.template,
                "response": c.text, "boxed": boxed, "correct": grade(boxed, p["answers"]),
                "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids),
            })
    out_dir = OUT / args.gen_dir
    write_jsonl(out_dir / f"{args.tag}.jsonl", rows)

    by_pid = defaultdict(list)
    for r in rows:
        if r["problem_id"] not in ILL_POSED:
            by_pid[r["problem_id"]].append(r["correct"])
    contest = {p["problem_id"]: p["contest"] for p in problems}
    lines = [f"{args.tag} ({args.model}): {len(problems)} problems x {args.n} samples, template {args.template}",
             f"load {t1 - t0:.0f}s, generation {t2 - t1:.0f}s, "
             f"{sum(r['n_tokens'] for r in rows) / (t2 - t1):.0f} tokens/s",
             f"median length {sorted(r['n_tokens'] for r in rows)[len(rows) // 2]} tokens, "
             f"truncated {sum(r['finish_reason'] == 'length' for r in rows) / len(rows):.1%}, "
             f"no \\boxed {sum(r['boxed'] is None for r in rows) / len(rows):.1%}"]
    for name in ["all", "AMC10", "AMC12", "AIME"]:
        pids = [pid for pid in by_pid if name == "all" or contest[pid] == name]
        if pids:
            p1 = sum(sum(by_pid[q]) / len(by_pid[q]) for q in pids) / len(pids)
            pk = sum(any(by_pid[q]) for q in pids)
            lines.append(f"{name:6s} problems {len(pids):3d}  pass@1 {p1:.3f}  pass@{args.n} {pk / len(pids):.3f}  "
                         f"solved at least once {pk}")
    lines.append(f"correct solutions to label: {sum(r['correct'] for r in rows if r['problem_id'] not in ILL_POSED)}")
    report = "\n".join(lines)
    (out_dir / f"{args.tag}.txt").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
