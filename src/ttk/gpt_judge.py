"""GPT judge pilot (Dec 15, Dr. Yin's point 1): does run B's variety gain over plain GRPO hold under a GPT judge, not just
the Qwen3.5-27B that also gave B its training reward? Re-labels the correct MATH-500 text answers (plain prompts) with
the SAME hint-blind prompt, hint-word masking and 21 types as the 27B (src/ttk/eval_idea1.py judge_text), then compares
differ per model, the paired CIs and the agreement with the 27B labels.

  test    /data/szp6118/conda-envs/cbd/bin/python src/ttk/gpt_judge.py label --limit 100   # random answers, both models
  full    /data/szp6118/conda-envs/cbd/bin/python src/ttk/gpt_judge.py label --cap 3       # resumes; stops at the $ cap
  repeat  /data/szp6118/conda-envs/cbd/bin/python src/ttk/gpt_judge.py repeat --n 200      # label noise: same answers twice
  report  /data/szp6118/conda-envs/cbd/bin/python src/ttk/gpt_judge.py report              # -> out/idea1/gpt_judge/<judge>.md

  --mask-names  also hide strategy names the answer gives itself ("using the **Brute Force** strategy"); half of B's answers
                open that way without any hint, and hint-word masking keeps those names. Own folder: <judge>_masked.

Labels go to out/idea1/gpt_judge/<judge>/labels.jsonl, one line per answer (model, problem, sample, type, tokens), written
as they arrive. Jobs of all models are shuffled together, so a drift in the API can't favour one model. --cap covers
everything spent so far in that folder. The key is OPENAI_API_KEY (environment, else ~/.secrets)."""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import random
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from judge import TYPE_MAX_CHARS, TYPE_PROMPT_BLIND, mask_hint_words, parse_type, type_list  # noqa: E402

EV = ROOT / "out/idea1/eval"
OUT = ROOT / "out/idea1/gpt_judge"
PRICES = {"gpt-6-luna": (0.10, 0.01, 0.50), "gpt-6.2-sol": (2.0, 0.10, 10.0)}  # $ per 1M tokens: input, cached input, output (OpenAI, Dec 12 2026)
TYPES = json.load(open(ROOT / "data/types/types.json"))["types"]
IDS = {t["id"] for t in TYPES}
NAME = {t["id"]: t["name"] for t in TYPES}
BLOCK = type_list(TYPES)
# The four trained strategies' names wherever they appear; any type's name when it is bold or called a strategy / method.
_ANY = "|".join(re.escape(t["name"]).replace(r"\ ", r"[\s-]+") for t in TYPES)
NAMES = re.compile(r"\bbrute[\s-]*forc(?:e|ed|ing)\b|\bcasework(?:[\s-]+enumeration)?\b|\bcoordinate[\s-]+geometry\b|"
                   r"\bdirect[\s-]+computation\b|\*\*(?:" + _ANY + r")\*\*|\b(?:" + _ANY +
                   r")(?=\W{1,4}(?:strategy|method|approach|technique)\b)", re.I)


def mask_names(text):
    return NAMES.sub("[method]", text)


RUNS = {"grpo": "Plain GRPO", "B": "Ours (B)", "A": "Fine-tune, then GRPO (A)", "C": "Hints only (C)", "sft": "Fine-tune only",
        "base": "Base", "A2": "Fine-tune, then GRPO, seed 2", "C2": "Hints only, seed 2", "UL": "Unlikeliness", "OB": "Outcome-based"}


def client():
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        for line in open(Path.home() / ".secrets"):
            n, _, v = line.strip().removeprefix("export ").partition("=")
            if n.strip() == "OPENAI_API_KEY":
                key = v.strip().strip("'\"")
    if not key:
        sys.exit("no OPENAI_API_KEY in the environment or ~/.secrets")
    return OpenAI(api_key=key, timeout=180, max_retries=6)


def folder(a):
    return OUT / (a.judge + ("_masked" if a.mask_names else ""))


def rows(model, suffix=""):
    return [json.loads(l) for l in open(EV / f"{model}_text_plain{suffix}.jsonl")]


def read(path):
    return [json.loads(l) for l in open(path)] if path.exists() else []


def cost(r, judge):
    i, c, o = PRICES[judge]
    return ((r["in"] - r["cached"]) * i + r["cached"] * c + r["out"] * o) / 1e6


def ask(cl, judge, effort, problem, resp, names):
    text = mask_hint_words(mask_names(resp) if names else resp)
    msg = TYPE_PROMPT_BLIND.format(types=BLOCK, problem=problem, solution=text[-TYPE_MAX_CHARS:])
    r = cl.responses.create(model=judge, input=[{"role": "user", "content": msg}], reasoning={"effort": effort},
                            max_output_tokens=4000, store=False, prompt_cache_key="multitudes-types")
    u = r.usage
    t, fit = parse_type(r.output_text or "", IDS)
    return {"type": t, "fit": fit, "in": u.input_tokens, "cached": u.input_tokens_details.cached_tokens,
            "out": u.output_tokens, "status": r.status}


def run(jobs, path, a):
    """jobs: (model, problem index, sample index, problem, response) -> appended to path; stops at the $ cap."""
    cl, lock, stop = client(), threading.Lock(), threading.Event()
    spent = sum(cost(r, a.judge) for p in path.parent.glob("*.jsonl") for r in read(p))
    start, done, errors, t0 = spent, 0, collections.Counter(), time.time()
    out = open(path, "a")

    def one(job):
        nonlocal spent, done
        if stop.is_set():
            return
        m, i, j, problem, resp = job
        try:
            r = ask(cl, a.judge, a.effort, problem, resp, a.mask_names)
        except Exception as e:  # not written, so a rerun retries it
            with lock:
                errors[type(e).__name__ + ": " + str(e)[:120]] += 1
                if sum(errors.values()) >= 50:
                    stop.set()
            return
        with lock:
            out.write(json.dumps({"model": m, "i": i, "j": j, **r}) + "\n")
            out.flush()
            spent += cost(r, a.judge)
            done += 1
            if done % 500 == 0:
                print(f"{done}/{len(jobs)} labels, ${spent:.3f} spent, {(time.time() - t0) / 60:.1f} min", flush=True)
            if spent >= a.cap:
                stop.set()

    with cf.ThreadPoolExecutor(a.threads) as pool:
        list(pool.map(one, jobs))
    out.close()
    print(f"{done}/{len(jobs)} labels in {(time.time() - t0) / 60:.1f} min, this run ${spent - start:.4f}, folder "
          f"total ${spent:.4f}" + (" (STOPPED: cap or too many errors)" if stop.is_set() else ""))
    for e, n in errors.most_common(5):
        print(f"  error x{n}: {e}")


def all_jobs(models):
    js = [(m, i, j, r["problem"], resp) for m in models for i, r in enumerate(rows(m))
          for j, (resp, c) in enumerate(zip(r["response"], r["correct"])) if c]
    random.Random(0).shuffle(js)
    return js


def label(a):
    d = folder(a)
    d.mkdir(parents=True, exist_ok=True)
    seen = {(r["model"], r["i"], r["j"]) for r in read(d / "labels.jsonl")}
    jobs = [x for x in all_jobs(a.models.split(",")) if x[:3] not in seen]
    print(f"{len(seen)} labels already there, {len(jobs)} to go" + (f", doing {a.limit}" if a.limit else ""))
    if a.only:  # e.g. out/audit2/key.jsonl: label exactly the human-audit answers (pid, i1, i2 per pair)
        want = set()
        for l in open(a.only):
            k = json.loads(l)
            want |= {(k["method"], k["pid"], k["i1"]), (k["method"], k["pid"], k["i2"])}
        pid = {m: [r["pid"] for r in rows(m)] for m in a.models.split(",")}
        jobs = [x for x in jobs if (x[0], pid[x[0]][x[1]], x[2]) in want]
    jobs = jobs[:a.limit] if a.limit else jobs
    run(jobs, d / "labels.jsonl", a)


def repeat(a):
    d = folder(a)
    first = {(r["model"], r["i"], r["j"]) for r in read(d / "labels.jsonl")}
    seen = {(r["model"], r["i"], r["j"]) for r in read(d / "repeat.jsonl")}
    jobs = [x for x in all_jobs(a.models.split(",")) if x[:3] in first][:a.n]
    run([x for x in jobs if x[:3] not in seen], d / "repeat.jsonl", a)


def per_problem(correct, types):
    """Per problem: correct answers, samples, pairs of typed correct answers, pairs whose types differ."""
    out = []
    for c, t in zip(correct, types):
        n = collections.Counter(x for ok, x in zip(c, t) if ok and x in IDS)
        k = sum(n.values())
        p = k * (k - 1) / 2
        out.append((sum(map(bool, c)), len(c), p, p - sum(v * (v - 1) / 2 for v in n.values())))
    return np.array(out, float)


differ = lambda s: s[:, 3].sum() / max(s[:, 2].sum(), 1)


def ci(x, y, reps=2000):
    rng = np.random.default_rng(0)
    v = [differ(x[k]) - differ(y[k]) for k in (rng.integers(0, len(x), len(x)) for _ in range(reps))]
    return f"{differ(x) - differ(y):+.3f} [{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}]"


def kappa(x, y):
    n, cx, cy = len(x), collections.Counter(x), collections.Counter(y)
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum(cx[l] * cy[l] for l in cx) / n ** 2
    return po, (po - pe) / (1 - pe)


def report(a):
    d = folder(a)
    recs = read(d / "labels.jsonl")
    lab = {(r["model"], r["i"], r["j"]): r["type"] for r in recs}
    S, Q, order, agree, share, bad = {}, {}, {}, {}, {}, {}
    for m in [m for m in RUNS if any(k[0] == m for k in lab)]:
        q = rows(m, ".blind")
        cor = [r["correct"] for r in q]
        g = [[lab.get((m, i, j)) if c else None for j, c in enumerate(r["correct"])] for i, r in enumerate(q)]
        missing = sum(1 for c, t in zip(cor, g) for ok, x in zip(c, t) if ok and x is None)
        order[m] = [r["pid"] for r in q]
        S[m], Q[m] = per_problem(cor, g), per_problem(cor, [r["type"] for r in q])
        pairs = [(x, y) for c, t, r in zip(cor, g, q) for ok, x, y in zip(c, t, r["type"]) if ok and x in IDS and y in IDS]
        agree[m] = (len(pairs), *kappa(*zip(*pairs)))
        share[m] = [collections.Counter(p[k] for p in pairs) for k in (0, 1)]
        bad[m] = (missing, sum(1 for t in g for x in t if x is not None and x not in IDS))
    assert len({tuple(o) for o in order.values()}) == 1, "models' problems are in different orders"
    spent = sum(cost(r, a.judge) for p in d.glob("*.jsonl") for r in read(p))
    L = [f"# GPT judge check: {a.judge}" + (", strategy names hidden" if a.mask_names else ""), "", f"MATH-500, plain prompts, 16 samples, correct answers only; same hint-blind "
         f"prompt, masking and 21 types as the Qwen3.5-27B judge. {len(recs)} labels, ${spent:.2f}.", "",
         "| model | accuracy | differ, GPT | differ, 27B | agreement with 27B | kappa | unlabeled / invalid |",
         "|---|---|---|---|---|---|---|"]
    for m in S:
        L.append(f"| {RUNS[m]} | {100 * S[m][:, 0].sum() / S[m][:, 1].sum():.1f}% | {differ(S[m]):.3f} | {differ(Q[m]):.3f} "
                 f"| {100 * agree[m][1]:.1f}% of {agree[m][0]} | {agree[m][2]:.2f} | {bad[m][0]} / {bad[m][1]} |")
    L += ["", "Difference in differ (paired bootstrap over problems, 95% CI):", "", "| | GPT | 27B |", "|---|---|---|"]
    ms = list(S)
    for x in ms:
        for y in ms:
            if ms.index(x) > ms.index(y):
                L.append(f"| {RUNS[x]} - {RUNS[y]} | {ci(S[x], S[y])} | {ci(Q[x], Q[y])} |")
    L += ["", "Share of correct answers per strategy (GPT / 27B):", "", "| strategy | " + " | ".join(RUNS[m] for m in ms) + " |",
          "|---|" + "---|" * len(ms)]
    tot = {m: agree[m][0] for m in ms}
    for t in sorted(IDS, key=lambda t: -max(share[m][0][t] / tot[m] for m in ms)):
        L.append(f"| {NAME[t]} | " + " | ".join(f"{100 * share[m][0][t] / tot[m]:.1f}% / {100 * share[m][1][t] / tot[m]:.1f}%" for m in ms) + " |")
    rep = read(d / "repeat.jsonl")
    if rep:
        xy = [(r["type"], lab[r["model"], r["i"], r["j"]]) for r in rep]
        po, k = kappa(*zip(*xy))
        L += ["", f"Same answer labeled twice: {100 * po:.1f}% the same label (n {len(xy)}, kappa {k:.2f})."]
    (OUT / f"{d.name}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["label", "repeat", "report"])
    ap.add_argument("--judge", default="gpt-6-luna", choices=list(PRICES))
    ap.add_argument("--models", default="grpo,B")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--cap", type=float, default=3.0, help="stop once the folder's total spend reaches this many $")
    ap.add_argument("--mask-names", action="store_true")
    ap.add_argument("--only", default="", help="jsonl of audit pairs; label only those answers")
    a = ap.parse_args()
    {"label": label, "repeat": repeat, "report": report}[a.cmd](a)
