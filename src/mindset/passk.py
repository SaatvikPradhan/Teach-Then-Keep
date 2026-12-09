"""Stage 2 (t21): pass@k on held-out problems for the base model and the step-200 checkpoints, to test whether RL's
narrowing of strategies also costs problems the model could solve given many tries (pass@k at large k).

Models: base Qwen2.5-Math-1.5B, (i) plain GRPO, (iv) full method λ 0.5, (iv) full method λ 2, all at step 200.
Problems: MATH-500 and AIME 2024 (30) from Oat's evaluation suite. 128 samples per problem, drawn as two independent
tasks of 64 (seed 0 and seed 1) so two GPUs can share a model. Sampling as in src/mindset/ckpt_eval.py (qwen_math
template, temperature 1, top_p 1, 3000 tokens); Oat's boxed grader; a truncated answer counts as wrong.
pass@k uses the unbiased estimator 1 - C(n-c, k) / C(n, k) (Chen et al. 2021), averaged over problems; differences
between models get a 95% paired bootstrap CI over problems.

  python src/mindset/passk.py queue     # tmux saatvik-passk: runs each task on whichever GPU in $PASSK_GPUS is free
  python src/mindset/passk.py report    # out/stage2/passk.md from whatever tasks are done
The queue only takes a GPU after it has had no process and < 2 GB used for 2 minutes, one task per GPU, and adds the
second GPU as soon as it frees up. Outputs: out/stage2/passk/<model>_seed<s>.jsonl.gz (responses kept for error
analysis). Run with the oat env (see scripts/mindset/passk.sh)."""
import argparse
import gzip
import json
import logging
import os
import subprocess
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ckpt_eval import BASE, EVAL_DATA, S2, checkpoint, grade_one, template  # noqa: E402

OUT = S2 / "passk"
REPORT = S2 / "passk.md"
MODELS = ["base", "i_grpo", "iv_full", "iv_full_l2", "iv_full_l2_blind"]  # last added Nov 30
NAMES = {"base": "base model", "i_grpo": "(i) plain GRPO", "iv_full": "(iv) full method, λ 0.5",
         "iv_full_l2": "(iv) full method, λ 2", "iv_full_l2_blind": "(iv) full method, λ 2, hint-blind judge"}
STEP = 200
SEEDS = [0, 1]
N_PER_TASK = 64
SPLITS = ["math", "aime"]
KS = [1, 2, 4, 8, 16, 32, 64, 128]
log = logging.getLogger("passk")


def model_path(name):
    return BASE if name == "base" else checkpoint(name, STEP)


def out_path(name, seed):
    return OUT / f"{name}_seed{seed}.jsonl.gz"


# ---------------------------------------------------------------- generation (subprocess, one model, one GPU)
def gen(a):
    import setproctitle
    setproctitle.setproctitle(f"Saatvik-passk-{a.name}-s{a.seed}")
    import multiprocessing as mp
    from datasets import load_from_disk
    from vllm import LLM, SamplingParams
    ds = load_from_disk(EVAL_DATA)
    rows = [{"split": s, "pid": i, "problem": x["problem"], "answer": x["answer"]}
            for s in SPLITS for i, x in enumerate(ds[s])][: a.limit or None]
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=0.8, max_model_len=4096, seed=a.seed,
              enforce_eager=True, enable_prefix_caching=True, max_num_seqs=512)
    t0 = time.time()
    outs = llm.generate([template(r["problem"]) for r in rows],
                        SamplingParams(n=a.n, temperature=1.0, top_p=1.0, max_tokens=3000))
    for r, o in zip(rows, outs):
        r["response"] = [c.text for c in o.outputs]
        r["truncated"] = [c.finish_reason == "length" for c in o.outputs]
    jobs = [(resp, r["answer"]) for r in rows for resp in r["response"]]
    with mp.get_context("spawn").Pool(16) as pool:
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
    with gzip.open(tmp, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, a.out)
    for s in SPLITS:
        c = [x for r in rows if r["split"] == s for x in r["correct"]]
        if c:
            print(f"[passk] {a.out} {s}: accuracy {np.mean(c):.3f}", flush=True)
    print(f"[passk] {a.out}: {len(jobs)} samples in {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- report
def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def load(name):
    """{split: (n per problem, correct per problem)} over the seeds done so far, or None."""
    files = [out_path(name, s) for s in SEEDS if out_path(name, s).exists()]
    if not files:
        return None
    by = {}
    for f in files:
        for l in gzip.open(f, "rt"):
            r = json.loads(l)
            n, c = by.get((r["split"], r["pid"]), (0, 0))
            by[(r["split"], r["pid"])] = (n + len(r["correct"]), c + sum(r["correct"]))
    out = {}
    for s in SPLITS:
        keys = sorted(k for k in by if k[0] == s)
        out[s] = (np.array([by[k][0] for k in keys]), np.array([by[k][1] for k in keys]))
    return out


def report():
    data = {m: load(m) for m in MODELS}
    data = {m: d for m, d in data.items() if d}
    if not data:
        return
    rng = np.random.default_rng(0)
    L = ["# Stage 2: pass@k at step 200", "",
         "128 samples per problem (two seeds of 64), temperature 1, 3000 tokens, truncated = wrong. pass@k = unbiased "
         "estimator, mean over problems. Δ = model minus base / minus plain GRPO at k = 128 (or the largest k done), "
         "95% paired bootstrap CI over problems. Samples per problem shown per model (64 = one seed done so far).", ""]
    for s in SPLITS:
        L += [f"## {s} ({len(next(iter(data.values()))[s][0])} problems)", "",
              "| model | samples | " + " | ".join(f"pass@{k}" for k in KS) + " | Δ vs base | Δ vs GRPO |",
              "|---|---|" + "---|" * len(KS) + "---|---|"]
        per = {}
        for m, d in data.items():
            n, c = d[s]
            per[m] = {k: np.array([pass_at_k(a, b, k) for a, b in zip(n, c)]) for k in KS if k <= n.min()}
        for m, d in data.items():
            n = d[s][0]
            cells = [f"{per[m][k].mean():.1%}" if k in per[m] else "-" for k in KS]
            deltas = []
            for ref in ("base", "i_grpo"):
                if ref == m or ref not in per:
                    deltas.append("-")
                    continue
                k = max(set(per[m]) & set(per[ref]))
                a, b = per[m][k], per[ref][k]
                boots = np.sort([(a[i] - b[i]).mean() for i in (rng.integers(0, len(a), len(a)) for _ in range(2000))])
                deltas.append(f"{(a - b).mean():+.1%} [{boots[50]:+.1%}, {boots[1949]:+.1%}] (k={k})")
            L.append(f"| {NAMES[m]} | {n.min()} | " + " | ".join(cells) + f" | {deltas[0]} | {deltas[1]} |")
        L.append("")
    REPORT.write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- queue: grab whichever listed GPU is free
def smi(*args):
    return subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True,
                          text=True).stdout.strip()


def gpu_free(i):
    uuid = smi("--query-gpu=uuid", "-i", str(i))
    used = smi("--query-gpu=memory.used", "-i", str(i))
    apps = smi("--query-compute-apps=gpu_uuid")
    return bool(uuid) and uuid not in apps and used.isdigit() and int(used) < 2000


def queue(a):
    OUT.mkdir(parents=True, exist_ok=True)
    gpus = [g.strip() for g in os.environ.get("PASSK_GPUS", "4,1").split(",")]
    tasks = [(m, s) for s in SEEDS for m in MODELS]  # every model gets 64 samples first
    running, free_since, failed = {}, {}, {}  # gpu -> (proc, task); gpu -> time first seen free; task -> fail times
    log.info(f"queue: {len(tasks)} tasks, GPUs {gpus}")
    while True:
        for g, (p, t) in list(running.items()):
            if p.poll() is not None:
                del running[g]
                if p.returncode == 0 and out_path(*t).exists():
                    log.info(f"done {t} on GPU {g}")
                    report()
                else:
                    failed.setdefault(t, []).append(time.time())
                    log.error(f"FAILED {t} on GPU {g} (exit {p.returncode}); retry in 30 min, try {len(failed[t])}")
        busy = {t for _, t in running.values()}
        todo = [t for t in tasks if not out_path(*t).exists() and t not in busy and len(failed.get(t, [])) < 3
                and time.time() - (failed.get(t) or [0])[-1] > 1800 and model_path(t[0])]
        left = [t for t in tasks if not out_path(*t).exists() and len(failed.get(t, [])) < 3]
        if not left and not running:
            report()
            log.info(f"all done, report in {REPORT}; failed: {[t for t in failed if not out_path(*t).exists()]}")
            return
        for g in gpus:
            if g in running or not todo:
                continue
            if not gpu_free(g):
                free_since.pop(g, None)
                continue
            free_since.setdefault(g, time.time())
            if time.time() - free_since[g] < int(os.environ.get("PASSK_FREE_SECS", 120)):
                continue
            t = todo.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, VLLM_ENABLE_V1_MULTIPROCESSING="0")
            cmd = [sys.executable, __file__, "gen", "--name", t[0], "--model", model_path(t[0]), "--seed", str(t[1]),
                   "--n", str(N_PER_TASK), "--out", str(out_path(*t))]
            lf = open(OUT / f"{t[0]}_seed{t[1]}.log", "a")
            running[g] = (subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT), t)
            free_since.pop(g, None)
            log.info(f"start {t} on GPU {g}")
        time.sleep(30)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%b %d %H:%M")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--name", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--n", type=int, default=N_PER_TASK)
    g.add_argument("--out", required=True)
    g.add_argument("--limit", type=int, default=0)
    sub.add_parser("queue")
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "gen":
        gen(a)
    elif a.cmd == "queue":
        import setproctitle
        setproctitle.setproctitle("Saatvik-passk-queue")
        queue(a)
    else:
        report()
        print(REPORT.read_text())


if __name__ == "__main__":
    main()
