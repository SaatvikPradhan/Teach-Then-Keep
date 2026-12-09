"""Stage 2 (t19): compare the four main runs' saved checkpoints on the same held-out problems, so plain GRPO and the
mindsets-only run (which never call the judge in training) can be compared with the novelty runs.

For each checkpoint (base model, then steps 50/100/150/200 of each run) on MATH-500 (held out from training):
  plain  16 samples per problem, no hint (how the model answers by default)
  hints  4 samples under each of the 4 text hints (data/stage2/mindset_texts.json), at base and steps 100/200 only
Sampling as in training (qwen_math template, temperature 1, top_p 1, 3000 tokens); grading with Oat's boxed grader;
a truncated answer counts as wrong. Every correct answer is typed by the same strategy-type judge (Qwen3.5-27B, same
prompt as train_mindset.py). Then out/stage2/ckpt_eval.md reports, per run and step:
  accuracy, pass@16, distinct types per problem, differ rate (share of pairs of correct answers to the same problem
  whose types differ), share of the top type, and each run minus plain GRPO at the same step (paired bootstrap over
  problems); in hints mode also cross - same (pilot_separation.py's measure).

  python src/mindset/ckpt_eval.py queue      # tmux saatvik-ckpteval: evaluates checkpoints as runs save them
  python src/mindset/ckpt_eval.py report     # rewrite the report from whatever is judged so far
Generation runs one model at a time on GPU $EVAL_GPU (default 1) in a subprocess; judging overlaps with the next
generation and uses the second judge (port 8418, GPU 2, tmux saatvik-judge2) plus the training judge (8417) whenever
no novelty run is training. Run with the oat env (see scripts/mindset/ckpt_eval.sh)."""
import argparse
import concurrent.futures as cf
import glob
import json
import logging
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT, ROOT  # noqa: E402

S2 = OUT / "stage2"
EV = Path(os.environ.get("CKPT_EVAL_DIR", S2 / "ckpt_eval"))  # override for tests
REPORT = S2 / "ckpt_eval.md" if "CKPT_EVAL_DIR" not in os.environ else EV / "report.md"
BASE = "/data/szp6118/models/Qwen2.5-Math-1.5B"
TEXTS = ROOT / "data" / "stage2" / "mindset_texts.json"
TYPES = ROOT / "data" / "types" / "types.json"
EVAL_DATA = "/data/szp6118/understand-r1-zero/datasets/evaluation_suite"
STATUS = S2 / "main_status.log"
RUNS = ["iv_full", "i_grpo", "iii_novelty", "ii_mindsets"]
ORDER = ["base", "i_grpo", "ii_mindsets", "iii_novelty", "iv_full", "iv_full_l2", "iv_full_l2_blind", "base7b", "oatzero7b"]  # report order
NAMES = {"base": "base model", "i_grpo": "(i) plain GRPO", "ii_mindsets": "(ii) mindsets only",
         "iii_novelty": "(iii) novelty only", "iv_full": "(iv) full method",
         "iv_full_l2": "(iv) full method, λ 2",
         "iv_full_l2_blind": "(iv) full method, λ 2, hint-blind judge",  # scripts/mindset/blind.sh
         "base7b": "Math-7B base", "oatzero7b": "Math-7B Oat-Zero (released plain RL)"}  # scripts/mindset/check7b.sh
NOVELTY_RUNS = {"iv_full", "iii_novelty"}
STEPS = [50, 100, 150, 200]
HINT_STEPS = [100, 200]
JUDGES = ["http://localhost:8418/v1", "http://localhost:8417/v1"]
TEMPLATE_HEAD = ("<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n"
                 "<|im_start|>user\n")
TEXT_INSERT = "<|im_end|>\n<|im_start|>assistant\n"
TOP = "direct_computation"
log = logging.getLogger("ckpt_eval")


def template(problem, hint=None):
    return TEMPLATE_HEAD + problem + ("\n" + hint if hint else "") + TEXT_INSERT


def stem(run, step, mode):
    return f"{run}_s{step:03d}_{mode}"


# ---------------------------------------------------------------- generation (subprocess, one model, GPU)
def grade_one(args):
    from understand_r1_zero.math_grader import boxed_reward_fn
    resp, ref = args
    return boxed_reward_fn(resp, ref, fast=True)[1]


def gen(a):
    import setproctitle
    setproctitle.setproctitle(f"Saatvik-ckpteval-{Path(a.out).stem}")
    import multiprocessing as mp
    from datasets import load_from_disk
    from vllm import LLM, SamplingParams
    ds = load_from_disk(EVAL_DATA)["math"]
    rows = [{"pid": i, "problem": x["problem"], "answer": x["answer"]} for i, x in enumerate(ds)][: a.limit or None]
    texts = json.loads(TEXTS.read_text())
    if a.mode == "plain":
        prompts, hints, n = [template(r["problem"]) for r in rows], [-1], 16
    else:
        prompts = [template(r["problem"], t) for r in rows for t in texts]
        hints, n = list(range(len(texts))), 4
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=4096, seed=a.seed, enforce_eager=True,  # as in Oat; torch.compile fails to link here
              enable_prefix_caching=True, max_num_seqs=512)
    outs = llm.generate(prompts, SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=3000))  # seeded by LLM(seed=...); a per-request seed could repeat the n samples
    per = len(hints)
    for i, r in enumerate(rows):
        r["hint"], r["response"], r["truncated"] = [], [], []
        for h in range(per):
            for c in outs[i * per + h].outputs:
                r["hint"].append(hints[h])
                r["response"].append(c.text)
                r["truncated"].append(c.finish_reason == "length")
    jobs = [(resp, r["answer"]) for r in rows for resp in r["response"]]
    with mp.get_context("spawn").Pool(16) as pool:  # no fork after CUDA/vLLM threads
        res = [pool.apply_async(grade_one, (j,)) for j in jobs]
        scores = []
        for x in res:
            try:
                scores.append(x.get(timeout=10))
            except Exception:
                scores.append(0.0)
    k = 0
    for r in rows:
        r["correct"] = [bool(scores[k + j] > 0 and not r["truncated"][j]) for j in range(len(r["response"]))]
        k += len(r["response"])
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, a.out)
    acc = np.mean([c for r in rows for c in r["correct"]])
    print(f"[ckpt_eval] {a.out}: {len(rows)} problems, accuracy {acc:.3f}", flush=True)


# ---------------------------------------------------------------- judging (main process, HTTP)
def training_judge_busy():
    """True while a novelty run is training (it needs the judge on 8417)."""
    if not STATUS.exists():
        return True
    started = None
    for line in STATUS.read_text().splitlines():
        m = re.match(r"^(\w+) (start|exit|SKIPPED)", line)
        if m:
            started = m.group(1) if m.group(2) == "start" else (None if m.group(1) == started else started)
    return started in NOVELTY_RUNS


def judge_up(url):
    import requests
    try:
        return requests.get(url + "/models", timeout=10).ok
    except Exception:
        return False


def judge_file(path, threads=96):
    import requests
    from judge import TYPE_MAX_CHARS, TYPE_PROMPT, parse_type, type_list
    types = json.loads(TYPES.read_text())["types"]
    ids, block = {t["id"] for t in types}, type_list(types)
    while True:
        urls = [u for u in JUDGES if judge_up(u) and not (u.endswith(":8417/v1") and training_judge_busy())]
        if urls:
            break
        log.info("no judge free, waiting")
        time.sleep(120)
    rows = [json.loads(l) for l in open(path)]
    sess = requests.Session()
    sess.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=threads * len(urls)))

    def call(job):
        n, problem, resp = job
        msg = TYPE_PROMPT.format(types=block, problem=template(problem), solution=resp[-TYPE_MAX_CHARS:])
        for attempt in range(3):
            try:
                r = sess.post(urls[n % len(urls)] + "/chat/completions", timeout=600, json={
                    "model": "judge", "messages": [{"role": "user", "content": msg}], "temperature": 0.0,
                    "max_tokens": 80})
                return parse_type(r.json()["choices"][0]["message"]["content"], ids)[0]
            except Exception as e:
                log.warning(f"judge call failed ({attempt}): {e}")
                time.sleep(2)
        return "judge_error"

    jobs, where = [], []
    for i, r in enumerate(rows):
        r["type"] = [None] * len(r["response"])
        for j, (resp, c) in enumerate(zip(r["response"], r["correct"])):
            if c:
                jobs.append((len(jobs), r["problem"], resp))
                where.append((i, j))
    st = time.time()
    with cf.ThreadPoolExecutor(threads * len(urls)) as pool:
        for (i, j), t in zip(where, pool.map(call, jobs)):
            rows[i]["type"][j] = t
    out = path.replace(".jsonl", ".typed.jsonl")
    with open(out + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(out + ".tmp", out)
    log.info(f"judged {path}: {len(jobs)} answers in {time.time() - st:.0f}s on {urls}")


# ---------------------------------------------------------------- report
def per_problem(rows, ids):
    """arrays over problems: correct, samples, any-correct, distinct types, pairs, differing pairs, top-type count,
    typed count, cross pairs, cross differing, same pairs, same differing."""
    out = []
    for r in rows:
        ok = [j for j, (c, t) in enumerate(zip(r["correct"], r["type"])) if c and t in ids]
        ts = [r["type"][j] for j in ok]
        p = d = c = cd = s = sd = 0
        for x, a in enumerate(ok):
            for b in ok[x + 1:]:
                diff = r["type"][a] != r["type"][b]
                p, d = p + 1, d + diff
                if r["hint"][a] == r["hint"][b]:
                    s, sd = s + 1, sd + diff
                else:
                    c, cd = c + 1, cd + diff
        out.append([sum(r["correct"]), len(r["correct"]), any(r["correct"]), len(set(ts)), p, d, ts.count(TOP),
                    len(ts), c, cd, s, sd])
    return np.array(out, dtype=float)


def boot_ci(stat, n, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.sort([stat(rng.integers(0, n, n)) for _ in range(B)])
    return v[int(0.025 * B)], v[int(0.975 * B)]


def report(out_path=REPORT):
    ids = {t["id"] for t in json.loads(TYPES.read_text())["types"]}
    data = {}
    for f in sorted(EV.glob("*.typed.jsonl")):
        m = re.match(r"(\w+?)_s(\d+)_(plain|hints)\.typed\.jsonl", f.name)
        rows = sorted((json.loads(l) for l in open(f)), key=lambda r: r["pid"])
        data[(m.group(1), int(m.group(2)), m.group(3))] = per_problem(rows, ids)
    if not data:
        return
    L = ["# Stage 2: the four runs' checkpoints on MATH-500", "",
         "Held-out MATH-500 (not in training). plain = 16 samples per problem with no hint; hints = 4 samples under each "
         "of the 4 text hints. Temperature 1, 3000 tokens, truncated = wrong. Correct answers typed by the strategy "
         "judge. differ = share of pairs of correct answers to the same problem whose types differ (higher = more "
         "varied). types = distinct types among a problem's correct answers. top = share of correct answers typed "
         f"{TOP}. vs GRPO = this run minus plain GRPO at the same step, 95% paired bootstrap CI over problems.", ""]
    for mode in ("plain", "hints"):
        keys = sorted((k for k in data if k[2] == mode), key=lambda k: (k[1], ORDER.index(k[0])))
        if not keys:
            continue
        L += [f"## {mode}", "", "| step | run | accuracy | pass@16 | types per problem | differ | top type | "
              "differ vs GRPO [95% CI] |" + (" cross - same [95% CI] |" if mode == "hints" else ""),
              "|---|---|---|---|---|---|---|---|" + ("---|" if mode == "hints" else "")]
        for k in keys:
            a = data[k]
            run, step = k[0], k[1]
            has = a[:, 7] > 0
            differ = a[:, 5].sum() / max(a[:, 4].sum(), 1)
            ref = data.get(("base", 0, mode) if step == 0 else ("i_grpo", step, mode))
            vs = "-"
            if ref is not None and run not in ("i_grpo", "base"):
                fd = lambda x, idx: x[idx, 5].sum() / max(x[idx, 4].sum(), 1)
                n = len(a)
                lo, hi = boot_ci(lambda idx: fd(a, idx) - fd(ref, idx), n)
                vs = f"{fd(a, np.arange(n)) - fd(ref, np.arange(n)):+.3f} [{lo:+.3f}, {hi:+.3f}]"
            row = (f"| {step} | {NAMES[run]} | {a[:, 0].sum() / a[:, 1].sum():.1%} | {a[:, 2].mean():.1%} | "
                   f"{a[has, 3].mean():.2f} | {differ:.3f} | {a[:, 6].sum() / max(a[:, 7].sum(), 1):.0%} | {vs} |")
            if mode == "hints":
                cms = lambda idx: a[idx, 9].sum() / max(a[idx, 8].sum(), 1) - a[idx, 11].sum() / max(a[idx, 10].sum(), 1)
                lo, hi = boot_ci(cms, len(a))
                row += f" {cms(np.arange(len(a))):+.3f} [{lo:+.3f}, {hi:+.3f}] |"
            L.append(row)
        L.append("")
    Path(out_path).write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- queue
def checkpoint(run, step):
    """Path of a run's saved step if it is fully written (no file changed in the last 5 minutes), else None."""
    for d in glob.glob(str(S2 / f"main_{run}" / "debug_*" / "saved_models" / f"step_{step:05d}")):
        files = glob.glob(d + "/*")
        if any(f.endswith(".safetensors") for f in files) and time.time() - max(os.path.getmtime(f) for f in files) > 300:
            return d
    return None


def all_tasks():
    """In order of use: step by step across runs, so each run can be compared with plain GRPO as soon as both exist."""
    t = [("base", 0, "plain")] + [(r, s, "plain") for s in STEPS for r in RUNS] + [("base", 0, "hints")]
    t += [(r, s, "hints") for s in HINT_STEPS for r in ("iv_full", "i_grpo", "ii_mindsets", "iii_novelty")]
    # Nov 28: the λ 2 rerun of the full method (scripts/mindset/extra.sh), queued by scripts/mindset/ckpt_eval_l2.sh
    t += [("iv_full_l2", s, "plain") for s in STEPS] + [("iv_full_l2", s, "hints") for s in HINT_STEPS]
    # Nov 30: the λ 2 rerun with the hint-blind judge in training (scripts/mindset/blind.sh), queued by scripts/mindset/eval_blind.sh
    # (step-200 hints first: it is the one compared with the first λ 2 run under the hint-blind judge)
    t += [("iv_full_l2_blind", s, "hints") for s in HINT_STEPS[::-1]] + [("iv_full_l2_blind", s, "plain") for s in STEPS]
    return t


def queue(a):
    EV.mkdir(parents=True, exist_ok=True)
    judger = cf.ThreadPoolExecutor(1)
    submitted, failed = set(), {}  # failed: stem -> time; retried after 30 min (e.g. GPU busy with someone else's job)

    def judge_and_report(path):
        try:
            judge_file(path)
            report()
        except Exception:
            log.exception(f"judging {path} failed")

    while True:
        gen_todo = []
        for run, step, mode in all_tasks():
            s = stem(run, step, mode)
            g, typed = EV / f"{s}.jsonl", EV / f"{s}.typed.jsonl"
            if typed.exists() or time.time() - failed.get(s, 0) < 1800:
                continue
            if g.exists():
                if s not in submitted:
                    submitted.add(s)
                    judger.submit(judge_and_report, str(g))
                continue
            path = BASE if run == "base" else checkpoint(run, step)
            if path:
                gen_todo.append((s, path, mode))
        if gen_todo:
            s, path, mode = gen_todo[0]
            log.info(f"generating {s} from {path}")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("EVAL_GPU", "1"),
                       VLLM_ENABLE_V1_MULTIPROCESSING="0")
            cmd = [sys.executable, __file__, "gen", "--model", path, "--mode", mode, "--out", str(EV / f"{s}.jsonl")]
            if subprocess.run(cmd, env=env).returncode != 0:
                log.error(f"generation failed for {s}")
                failed[s] = time.time()
            continue
        done = all((EV / f"{stem(*t)}.typed.jsonl").exists() for t in all_tasks())
        if done:
            report()
            log.info(f"all done, report in {REPORT}; failed: {sorted(failed)}")
            return
        time.sleep(300)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%b %d %H:%M")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--model", required=True)
    g.add_argument("--mode", choices=["plain", "hints"], required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--limit", type=int, default=0)
    j = sub.add_parser("judge")
    j.add_argument("file")
    sub.add_parser("queue")
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "gen":
        gen(a)
    elif a.cmd == "judge":
        judge_file(a.file)
    elif a.cmd == "queue":
        import setproctitle
        setproctitle.setproctitle("Saatvik-ckpteval-queue")
        queue(a)
    else:
        report()
        print(REPORT.read_text())


if __name__ == "__main__":
    main()
