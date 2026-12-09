"""Stage 1 (H1) test on the held-out MATH problems (08_stage1_data.py pool): does the prefix decide the strategy?

  gen    sample n solutions per held-out problem under each of the m type prefixes, for one model:
           --mode token  the fine-tuned models (09_sft.py): the type's token right after the assistant turn starts
           --mode text   the base model told the type in words (the type's "Solve this by ..." line in the user turn):
                         does naming a strategy already steer it, with no training?
           --mode none   the base model with no prefix, n x m samples: the natural mix of types
         -> out/stage1/h1/gen/<tag>.jsonl (then type-label with 07_type_judge.py label)
  score  per condition: accuracy by prefix; separation d (mean over problems and prefix pairs of one minus the overlap
         of the two type distributions, the proposal's d) next to its no-effect value (prefixes shuffled within each
         problem); adherence (share of solutions whose type is the prefix's type) next to how often the base model
         uses that type unprompted. Real vs shuffled-token model: paired bootstrap over problems.
         H1 holds if the real model's separation beats the shuffled control's with the 95% interval above 0.

    CUDA_VISIBLE_DEVICES=1 python src/stage1/10_h1.py gen --model out/stage1/sft_real --tag real --mode token
    CUDA_VISIBLE_DEVICES=2 python src/stage1/10_h1.py gen --model /data/szp6118/models/Qwen2.5-Math-1.5B --tag base-text --mode text
    python src/stage1/10_h1.py score"""
import argparse
import importlib
import json
import random
from collections import Counter, defaultdict
from itertools import combinations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: common.py, judge.py
from common import OUT, ROOT, name_process, read_jsonl, write_jsonl

S1 = ROOT / "data" / "stage1"
H1 = OUT / "stage1" / "h1"
BASE = "/data/szp6118/models/Qwen2.5-Math-1.5B"
USER = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{problem}\n"
ASK = "Please reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n<|im_start|>assistant\n"
TAGS = ["base-none", "base-text", "real", "shuffled"]


def h1dir(args):
    return OUT / "stage1" / f"h1{args.suffix}"


def gen(args):
    name_process(f"h1-{args.tag}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "measure"))
    g2 = importlib.import_module("02_generate")
    meta = json.loads((S1 / f"sft_types{args.suffix}.json").read_text())
    problems = read_jsonl(S1 / "math_heldout.jsonl")
    si, sn = map(int, args.shard.split("/"))
    problems = problems[si::sn]
    jobs = []  # (problem, prefix, prompt, n)
    for p in problems:
        if args.mode == "none":
            jobs.append((p, "none", (USER + ASK).format(problem=p["problem"]), args.n * len(meta["types"])))
        for t in meta["types"] if args.mode != "none" else []:
            if args.mode == "token":
                prompt = (USER + ASK).format(problem=p["problem"]) + meta["tokens"][t]
            else:
                prompt = (USER + meta["type_info"][t]["instruction"] + "\n" + ASK).format(problem=p["problem"])
            jobs.append((p, t, prompt, args.n))

    from vllm import LLM, SamplingParams
    llm = LLM(args.model, dtype="bfloat16", max_model_len=args.max_tokens + 1024, gpu_memory_utilization=0.9,
              seed=args.seed)
    outs = llm.generate([j[2] for j in jobs],
                        [SamplingParams(n=j[3], temperature=1.0, top_p=0.95, max_tokens=args.max_tokens,
                                        seed=args.seed, stop=g2.STOPS["qwen-boxed"]) for j in jobs])
    rows = []
    for (p, prefix, _, _), o in zip(jobs, outs):
        for i, c in enumerate(o.outputs):
            boxed = g2.last_boxed(c.text)
            rows.append({"problem_id": p["problem_id"], "model": args.tag, "prefix": prefix, "sample": i,
                         "response": c.text, "boxed": boxed, "correct": g2.grade(boxed, p["answers"]),
                         "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids)})
    write_jsonl(h1dir(args) / "gen" / (f"{args.tag}.jsonl" if sn == 1 else f"{args.tag}-s{si}.jsonl"), rows)
    acc = defaultdict(list)
    for r in rows:
        acc[r["prefix"]].append(r["correct"])
    print(args.tag, {k: f"{sum(v) / len(v):.3f}" for k, v in acc.items()})


def by_problem(rows, types):
    """problem -> prefix -> list of types of its correct, validly typed solutions"""
    d = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["type"] not in ("invalid", "parse_error"):
            d[r["problem_id"]][r["prefix"]].append(r["type"])
    return d


def separation(groups):
    """mean over prefix pairs of 1 - sum_t min(p_i(t), p_j(t))"""
    dists = []
    for g in groups:
        c = Counter(g)
        dists.append({t: v / len(g) for t, v in c.items()})
    vals = [1 - sum(min(a.get(t, 0), b.get(t, 0)) for t in set(a) | set(b)) for a, b in combinations(dists, 2)]
    return sum(vals) / len(vals)


def sep_and_null(per_prefix, types, rng, n_perm=100):
    groups = [per_prefix[t] for t in types]
    real = separation(groups)
    pooled = [x for g in groups for x in g]
    sizes = [len(g) for g in groups]
    null = 0.0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        out, k = [], 0
        for s in sizes:
            out.append(pooled[k:k + s])
            k += s
        null += separation(out)
    return real, null / n_perm


def boot(vals, rng, b=2000):
    n = len(vals)
    means = sorted(sum(rng.choice(vals) for _ in range(n)) / n for _ in range(b))
    return sum(vals) / n, means[int(0.025 * b)], means[int(0.975 * b)]


def score(args):
    rng = random.Random(0)
    meta = json.loads((S1 / f"sft_types{args.suffix}.json").read_text())
    types = meta["types"]
    H1 = h1dir(args)
    have = {t for t in TAGS if (H1 / f"types_{t}.jsonl").exists()}
    gens = {t: read_jsonl(H1 / "gen" / f"{t}.jsonl") for t in TAGS if (H1 / "gen" / f"{t}.jsonl").exists()}
    labs = {t: read_jsonl(H1 / f"types_{t}.jsonl") for t in have}
    lines = [f"# H1: does the prefix decide the strategy? ({len(read_jsonl(S1 / 'math_heldout.jsonl'))} held-out MATH "
             f"problems, types: {', '.join(types)})", ""]

    natural = Counter()
    if "base-none" in labs:
        natural = Counter(r["type"] for r in labs["base-none"] if r["type"] not in ("invalid", "parse_error"))
        tot = sum(natural.values())
        lines += ["Base model, no prefix: share of correct solutions by type: " +
                  ", ".join(f"{t} {natural[t] / tot:.0%}" for t in types) +
                  f", other types {1 - sum(natural[t] for t in types) / tot:.0%}", ""]

    lines += ["| Condition | Accuracy by prefix | Problems | Separation d | No-effect d | d minus no-effect | Adherence |",
              "|---|---|---:|---:|---:|---:|---:|"]
    per_problem = {}
    for tag in ["base-text", "real", "shuffled"]:
        if tag not in labs:
            continue
        acc = defaultdict(list)
        for r in gens[tag]:
            acc[r["prefix"]].append(r["correct"])
        bp = by_problem(labs[tag], types)
        ok = [p for p in bp if all(len(bp[p][t]) >= args.min_correct for t in types)]
        sep = {p: sep_and_null(bp[p], types, rng) for p in ok}
        per_problem[tag] = {p: s[0] - s[1] for p, s in sep.items()}
        typed = [r for r in labs[tag] if r["type"] not in ("invalid", "parse_error")]
        adh = sum(r["type"] == r["prefix"] for r in typed) / max(1, len(typed))
        d = sum(s[0] for s in sep.values()) / max(1, len(sep))
        dn = sum(s[1] for s in sep.values()) / max(1, len(sep))
        lines.append(f"| {tag} | " + ", ".join(f"{t} {sum(acc[t]) / len(acc[t]):.2f}" for t in types) +
                     f" | {len(ok)} | {d:.3f} | {dn:.3f} | {d - dn:+.3f} | {adh:.0%} |")
        per_type = ", ".join(f"{t} {sum(r['type'] == t for r in typed if r['prefix'] == t) / max(1, sum(r['prefix'] == t for r in typed)):.0%}"
                             for t in types)
        lines.append(f"|  | adherence by prefix: {per_type} | | | | | |")
        # lift: how much more often type t is used under its own prefix than under the other prefixes
        lift = []
        for t in types:
            own = [r["type"] == t for r in typed if r["prefix"] == t]
            other = [r["type"] == t for r in typed if r["prefix"] != t]
            lift.append((t, sum(own) / max(1, len(own)) - sum(other) / max(1, len(other))))
        lines.append(f"|  | lift (own prefix minus other prefixes): " + ", ".join(f"{t} {v:+.0%}" for t, v in lift) +
                     f"; mean {sum(v for _, v in lift) / len(lift):+.1%} | | | | | |")
    if natural:
        tot = sum(natural.values())
        lines += ["", "Adherence by chance (base model, no prefix, uses the named type anyway): " +
                  f"{sum(natural[t] for t in types) / tot / len(types):.0%} on average"]

    if "real" in per_problem and "shuffled" in per_problem:
        common = sorted(set(per_problem["real"]) & set(per_problem["shuffled"]))
        diff = [per_problem["real"][p] - per_problem["shuffled"][p] for p in common]
        m, lo, hi = boot(diff, rng)
        verdict = "H1 SUPPORTED" if lo > 0 else "H1 NOT SUPPORTED"
        lines += ["", f"Real minus shuffled, separation above no-effect, paired over {len(common)} problems: "
                      f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {verdict}"]
    if "base-text" in per_problem:
        vals = list(per_problem["base-text"].values())
        m, lo, hi = boot(vals, rng)
        lines.append(f"Base model told the type in words, separation above no-effect: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    lines += ["", f"Problems count only if every prefix has {args.min_correct}+ correct, typed solutions. No-effect d: "
                  "the same solutions with prefixes shuffled within the problem (100 shuffles), so it is what d would "
                  "be if the prefix did nothing, given the sample sizes."]
    (OUT / "stage1" / f"h1{args.suffix}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["gen", "score"])
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--tag")
    ap.add_argument("--mode", choices=["token", "text", "none"])
    ap.add_argument("--n", type=int, default=16, help="samples per (problem, prefix)")
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-correct", type=int, default=2)
    ap.add_argument("--suffix", default="", help="Plan B: reads data/stage1/sft_types<suffix>.json, "
                    "writes out/stage1/h1<suffix>/ and h1<suffix>.md")
    ap.add_argument("--shard", default="0/1", help="gen: i/n splits the problems; writes <tag>-s<i>.jsonl")
    args = ap.parse_args()
    gen(args) if args.cmd == "gen" else score(args)


if __name__ == "__main__":
    main()
