"""Idea 1 evaluation (Dec 3): the tag check (go/no-go after SFT) and the final comparison of the RL runs.

Models (--models, comma-separated): base, grpo (Stage 2 plain GRPO, step 200), sft (out/idea1/sft), and the Idea 1 RL
runs by name, A / B / C, with an optional step (A@100; default 200), read from out/idea1/rl_<name>.
For each model, on MATH-500 (held out), as in Stage 2 (src/mindset/ckpt_eval.py, code_strategy.py):
  text plain  16 samples, no hint             text hints  4 samples under each of the 4 hints
  code plain  16 programs, no hint            code hints  4 programs under each hint
Text answers: graded with Oat's grader, correct ones labeled by the HINT-BLIND judge (hint wording masked, "label the
method that produces the answer"; same as step 2 and the blind RL reward). Code answers: run in the sandbox, labeled by
AST rules (no LLM). Generation files already made in Stage 2 for base / grpo are reused.

Report out/idea1/eval.md, per model: accuracy; differ (plain); adherence = share of correct answers under hint i whose
label is hint i's strategy; cross - same (hints); each vs plain GRPO with 95% paired bootstrap CIs over problems.
Go/no-go for the SFT model (printed at the end):
  GO if (1) blind-judge adherence on the 3 non-direct hints averages >= 50%, (2) code cross - same is above GRPO's
  (CI excludes 0), (3) plain text accuracy is within 5 points of the base model's.

  python src/ttk/eval_idea1.py run --models sft --gpu 4      # needs the judge on $JUDGE_URL (scripts/ttk/eval.sh)
  python src/ttk/eval_idea1.py report"""
import argparse
import concurrent.futures as cf
import glob
import json
import logging
import os
import shutil
import subprocess
import threading
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/mindset"))
from ckpt_eval import BASE, boot_ci, checkpoint  # noqa: E402
from code_strategy import HINT_CLASS  # noqa: E402
from code_strategy import per_problem as code_per_problem  # noqa: E402

EV = Path(os.environ.get("EVAL_DIR", ROOT / "out/idea1/eval"))
REPORT = Path(os.environ.get("EVAL_REPORT", ROOT / "out/idea1/eval.md"))
S2 = ROOT / "out/stage2"
STRATS = ["direct_computation", "brute_force", "coordinate_geometry", "casework_enumeration"]  # = hint order
URL = os.environ.get("JUDGE_URL", "http://localhost:8423/v1")
OAT_PY = "/data/szp6118/conda-envs/oat/bin/python"
# Stage 2 generation files to reuse (same sampling): (model, kind, mode) -> path
REUSE = {("base", "text", "plain"): S2 / "ckpt_eval/base_s000_plain.jsonl",
         ("base", "text", "hints"): S2 / "ckpt_eval/base_s000_hints.jsonl",
         ("grpo", "text", "plain"): S2 / "ckpt_eval/i_grpo_s200_plain.jsonl",
         ("grpo", "text", "hints"): S2 / "ckpt_eval/i_grpo_s200_hints.jsonl",
         ("base", "code", "plain"): S2 / "code_strategy/base_s000_plain.jsonl",
         ("base", "code", "hints"): S2 / "code_strategy/base_s000_hints.jsonl",
         ("grpo", "code", "plain"): S2 / "code_strategy/i_grpo_s200_plain.jsonl",
         ("grpo", "code", "hints"): S2 / "code_strategy/i_grpo_s200_hints.jsonl"}
log = logging.getLogger("eval_idea1")


# Dec 12: larger models (scale-up); out/scale/<name> holds their fine-tuned / RL checkpoints
EXTRA = {"base14": "/data/szp6118/hf_cache/hub/models--Qwen--Qwen2.5-14B/snapshots/97e1e76335b7017d8f67c08a19d103c0504298c9",
         "base32": "/data/szp6118/hf_cache/hub/models--Qwen--Qwen2.5-32B/snapshots"}


def model_path(name):
    if name in EXTRA:
        p = EXTRA[name]
        return p if os.path.exists(os.path.join(p, "config.json")) else (glob.glob(p + "/*/")[0] if glob.glob(p + "/*/") else None)
    if (ROOT / "out/scale" / name / "config.json").exists():
        return str(ROOT / "out/scale" / name)
    if name == "base":
        return BASE
    if name == "grpo":
        return checkpoint("i_grpo", 200)
    if name.startswith("sft"):  # sft, sft4h, sftrand -> out/idea1/<name>
        p = ROOT / "out/idea1" / name
        return str(p) if (p / "config.json").exists() else None
    run, _, step = name.partition("@")
    step = int(step or 200)
    rl_dir = Path(os.environ.get("EVAL_RL_DIR", ROOT / "out/idea1"))  # Dec 12: out/scale/<size> for larger models
    for d in glob.glob(str(rl_dir / f"rl_{run}" / "debug_*" / "saved_models" / f"step_{step:05d}")):
        if os.path.exists(os.path.join(d, "adapter_config.json")):  # LoRA checkpoint: merge once for vLLM
            m = d + "_merged"
            if not os.path.exists(os.path.join(m, "config.json")):
                subprocess.run(["/data/szp6118/conda-envs/cbd/bin/python", str(ROOT / "src/scale/merge_lora.py"), d,
                                "--base", os.environ.get("EVAL_LORA_BASE", "")] if os.environ.get("EVAL_LORA_BASE")
                               else ["/data/szp6118/conda-envs/cbd/bin/python", str(ROOT / "src/scale/merge_lora.py"), d],
                               check=True)
            return m
        if any(f.endswith(".safetensors") for f in os.listdir(d)):
            return d
    return None


def fname(model, kind, mode):
    return EV / f"{model.replace('@', '_s')}_{kind}_{mode}.jsonl"


# ---------------------------------------------------------------- generation + labeling
def generate(model, kind, mode, gpu):
    out = fname(model, kind, mode)
    if out.exists():
        return out
    src = REUSE.get((model, kind, mode))
    if src and src.exists():
        shutil.copy(src, out)
        return out
    path = model_path(model)
    if not path:
        raise FileNotFoundError(f"no checkpoint for {model}")
    script = ROOT / ("src/mindset/ckpt_eval.py" if kind == "text" else "src/mindset/code_strategy.py")
    cmd = [OAT_PY, str(script), "gen", "--model", path, "--mode", mode, "--out", str(out)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VLLM_ENABLE_V1_MULTIPROCESSING="0",
               VLLM_PROCESS_NAME_PREFIX="Saatvik", PYTHONPATH="/data/szp6118/understand-r1-zero:" + str(ROOT / "src"))
    log.info(f"generating {out.name} from {path} on GPU {gpu}")
    if subprocess.run(cmd, env=env, cwd="/data/szp6118/understand-r1-zero").returncode != 0:
        raise RuntimeError(f"generation failed: {out.name}")
    return out


def judge_text(path, threads=96):
    """Hint-blind labels for every correct text answer -> <path>.blind.jsonl (field 'type')."""
    import requests
    from judge import TYPE_MAX_CHARS, TYPE_PROMPT_BLIND, mask_hint_words, parse_type, type_list
    out = Path(str(path).replace(".jsonl", ".blind.jsonl"))
    if out.exists():
        return out
    types = json.load(open(ROOT / "data/types/types.json"))["types"]
    ids, block = {t["id"] for t in types}, type_list(types)
    rows = [json.loads(l) for l in open(path)]
    sess = requests.Session()
    sess.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=threads))

    def call(job):
        problem, resp = job
        msg = TYPE_PROMPT_BLIND.format(types=block, problem=problem, solution=mask_hint_words(resp)[-TYPE_MAX_CHARS:])
        for _ in range(3):
            try:
                r = sess.post(URL + "/chat/completions", timeout=600, json={
                    "model": "judge", "messages": [{"role": "user", "content": msg}], "temperature": 0.0,
                    "max_tokens": 80}).json()
                return parse_type(r["choices"][0]["message"]["content"], ids)[0]
            except Exception:
                time.sleep(2)
        return "judge_error"

    jobs, where = [], []
    for i, r in enumerate(rows):
        r["type"] = [None] * len(r["response"])
        for j, (resp, c) in enumerate(zip(r["response"], r["correct"])):
            if c:
                jobs.append((r["problem"], resp))
                where.append((i, j))
    st = time.time()
    with cf.ThreadPoolExecutor(threads) as pool:
        for (i, j), t in zip(where, pool.map(call, jobs)):
            rows[i]["type"][j] = t
    with open(str(out) + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(str(out) + ".tmp", out)
    log.info(f"judged {path.name}: {len(jobs)} answers in {(time.time() - st) / 60:.0f} min")
    return out


def run_code(path):
    """Sandbox run + AST labels -> <path>.coded.jsonl (code_strategy.py run, in a child process: math_verify needs
    the main thread)."""
    out = Path(str(path).replace(".jsonl", ".coded.jsonl"))
    if not out.exists():
        env = dict(os.environ, PYTHONPATH="/data/szp6118/understand-r1-zero:" + str(ROOT / "src"))
        subprocess.run([OAT_PY, str(ROOT / "src/mindset/code_strategy.py"), "run", str(path)], env=env, check=True,
                       cwd="/data/szp6118/understand-r1-zero")
    return out


def run(a):
    EV.mkdir(parents=True, exist_ok=True)
    models = a.models.split(",")
    labeler = cf.ThreadPoolExecutor(2)  # judging / code runs overlap with the next generation
    jobs = [(m, kind, mode) for m in models for kind in os.environ.get("EVAL_KINDS", "text,code").split(",") for mode in os.environ.get("EVAL_MODES", "hints,plain").split(",")]
    futs, lock = [], threading.Lock()

    def worker(gpu):  # one generation at a time per GPU in --gpu (comma-separated), text first
        while True:
            with lock:
                if not jobs:
                    return
                m, kind, mode = jobs.pop(0)
            try:
                g = generate(m, kind, mode, gpu)
            except Exception as e:
                log.error(str(e))
                continue
            with lock:
                futs.append(labeler.submit(judge_text if kind == "text" else run_code, g))

    ths = [threading.Thread(target=worker, args=(g,)) for g in str(a.gpu).split(",")]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    for f in futs:
        try:
            f.result()
        except Exception:
            log.exception("labeling failed")
    report()
    print(REPORT.read_text())


# ---------------------------------------------------------------- report
def text_stats(rows, ids):
    """Per problem: [correct, samples, pairs, differ, cross pairs, cross differ, same pairs, same differ]
    and per hint: (correct typed, matching the hint)."""
    out, adh = [], {h: [0, 0] for h in range(4)}
    for r in rows:
        ok = [j for j, (c, t) in enumerate(zip(r["correct"], r["type"])) if c and t in ids]
        p = d = c = cd = s = sd = 0
        for x, i in enumerate(ok):
            for j in ok[x + 1:]:
                diff = r["type"][i] != r["type"][j]
                p, d = p + 1, d + diff
                if r["hint"][i] == r["hint"][j]:
                    s, sd = s + 1, sd + diff
                else:
                    c, cd = c + 1, cd + diff
        for j in ok:
            h = r["hint"][j]
            if h >= 0:
                adh[h][0] += 1
                adh[h][1] += r["type"][j] == STRATS[h]
        out.append([sum(r["correct"]), len(r["correct"]), p, d, c, cd, s, sd])
    return np.array(out, dtype=float), adh


def code_adherence(rows):
    adh = {h: [0, 0] for h in range(4)}
    for r in rows:
        for h, c, s in zip(r["hint"], r["correct"], r["strategy"]):
            if h >= 0 and c and s and s != "hardcoded":
                adh[h][0] += 1
                adh[h][1] += s == HINT_CLASS[h]
    return adh


def load(path):
    if not path.exists():
        return None
    return sorted((json.loads(l) for l in open(path)), key=lambda r: r["pid"])


def ci_vs(a, b, f):
    if b is None or len(a) != len(b):
        return "-"
    n, allx = len(a), np.arange(len(a))
    lo, hi = boot_ci(lambda idx: f(a, idx) - f(b, idx), n)
    return f"{f(a, allx) - f(b, allx):+.3f} [{lo:+.3f}, {hi:+.3f}]"


def report():
    ids = {t["id"] for t in json.load(open(ROOT / "data/types/types.json"))["types"]}
    models = []
    for f in sorted(EV.glob("*_text_plain.jsonl")) + sorted(EV.glob("*_code_plain.jsonl")):
        m = f.name.rsplit("_", 2)[0]
        if m not in models:
            models.append(m)
    order = ["base", "grpo", "sft"]
    models = [m for m in order if m in models] + sorted(m for m in models if m not in order)
    differ = lambda a, idx: a[idx, 3].sum() / max(a[idx, 2].sum(), 1)
    cms = lambda a, idx: a[idx, 5].sum() / max(a[idx, 4].sum(), 1) - a[idx, 7].sum() / max(a[idx, 6].sum(), 1)
    cdiffer = lambda a, idx: a[idx, 1].sum() / max(a[idx, 0].sum(), 1)
    ccms = lambda a, idx: a[idx, 3].sum() / max(a[idx, 2].sum(), 1) - a[idx, 5].sum() / max(a[idx, 4].sum(), 1)
    T, C = {}, {}
    for m in models:
        for mode in ("plain", "hints"):
            r = load(Path(str(fname(m, "text", mode)).replace(".jsonl", ".blind.jsonl")))
            T[m, mode] = text_stats(r, ids) if r else None
            r = load(Path(str(fname(m, "code", mode)).replace(".jsonl", ".coded.jsonl")))
            C[m, mode] = (code_per_problem(r, "strategy"), code_adherence(r),
                          np.mean([c for x in r for c in x["correct"]])) if r else None
    g = lambda D, mode: D.get(("grpo", mode))
    pct = lambda x: f"{x[1] / max(x[0], 1):.0%}"
    L = ["# Idea 1: multi-strategy SFT, then RL", "",
         "MATH-500, held out. Text: 16 samples (plain) or 4 per hint (hints), temperature 1, labels from the hint-blind "
         "judge. Code: the same counts as Python programs, labels from AST rules. differ = share of pairs of correct "
         "answers to one problem with different labels. adherence = share of correct answers under a hint labeled "
         "with that hint's strategy (hints: direct / brute force / coordinates / casework). vs GRPO = minus plain "
         "GRPO (step 200), 95% paired bootstrap CI over problems.", "",
         "## Text (hint-blind judge)", "",
         "| model | accuracy plain | differ plain | vs GRPO | accuracy hints | adherence d / bf / co / ca | "
         "cross - same | vs GRPO |", "|---|---|---|---|---|---|---|---|"]
    for m in models:
        p, h = T[m, "plain"], T[m, "hints"]
        cells = [m]
        if p:
            a = p[0]
            cells += [f"{a[:, 0].sum() / a[:, 1].sum():.1%}", f"{differ(a, np.arange(len(a))):.3f}",
                      ci_vs(a, g(T, "plain")[0] if g(T, "plain") else None, differ) if m != "grpo" else "-"]
        else:
            cells += ["…"] * 3
        if h:
            a, adh = h
            cells += [f"{a[:, 0].sum() / a[:, 1].sum():.1%}", " / ".join(pct(adh[k]) for k in range(4)),
                      f"{cms(a, np.arange(len(a))):+.3f}",
                      ci_vs(a, g(T, "hints")[0] if g(T, "hints") else None, cms) if m != "grpo" else "-"]
        else:
            cells += ["…"] * 4
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "## Code (AST labels)", "",
          "| model | accuracy plain | differ plain | vs GRPO | accuracy hints | adherence d / bf / co / ca | "
          "cross - same | vs GRPO |", "|---|---|---|---|---|---|---|---|"]
    for m in models:
        p, h = C[m, "plain"], C[m, "hints"]
        cells = [m]
        if p:
            a = p[0]
            cells += [f"{p[2]:.1%}", f"{cdiffer(a, np.arange(len(a))):.3f}",
                      ci_vs(a, g(C, "plain")[0] if g(C, "plain") else None, cdiffer) if m != "grpo" else "-"]
        else:
            cells += ["…"] * 3
        if h:
            a = h[0]
            cells += [f"{h[2]:.1%}", " / ".join(pct(h[1][k]) for k in range(4)), f"{ccms(a, np.arange(len(a))):+.3f}",
                      ci_vs(a, g(C, "hints")[0] if g(C, "hints") else None, ccms) if m != "grpo" else "-"]
        else:
            cells += ["…"] * 4
        L.append("| " + " | ".join(cells) + " |")

    # go / no-go for the SFT model
    if T.get(("sft", "hints")) and C.get(("sft", "hints")) and T.get(("sft", "plain")) and T.get(("base", "plain")):
        adh = T["sft", "hints"][1]
        a1 = np.mean([adh[k][1] / max(adh[k][0], 1) for k in (1, 2, 3)])
        ok1 = a1 >= 0.5
        a, b = C["sft", "hints"][0], (C.get(("grpo", "hints")) or [None])[0]
        ok2 = False
        if b is not None and len(a) == len(b):
            lo, _ = boot_ci(lambda idx: ccms(a, idx) - ccms(b, idx), len(a))
            ok2 = lo > 0
        acc = lambda x: x[0][:, 0].sum() / x[0][:, 1].sum()
        gap = acc(T["sft", "plain"]) - acc(T["base", "plain"])
        ok3 = gap >= -0.05
        L += ["", "## Go / no-go (SFT model)", "",
              f"1. blind-judge adherence, brute force / coordinates / casework, mean {a1:.0%} (need >= 50%): "
              f"{'pass' if ok1 else 'FAIL'}",
              f"2. code cross - same above GRPO's (CI lower end > 0): {'pass' if ok2 else 'FAIL'}",
              f"3. plain text accuracy vs base {gap:+.1%} (need >= -5 points): {'pass' if ok3 else 'FAIL'}",
              "", f"**{'GO' if ok1 and ok2 and ok3 else 'NO-GO'}**"]
    REPORT.write_text("\n".join(L) + "\n")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%b %d %H:%M")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--models", default="base,grpo,sft")
    ap.add_argument("--gpu", default="4")
    a = ap.parse_args()
    import setproctitle
    setproctitle.setproctitle("Saatvik-idea1-eval")
    if a.cmd == "run":
        run(a)
    else:
        report()
        print(REPORT.read_text())


if __name__ == "__main__":
    main()
