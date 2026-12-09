"""Phase 1: does a forced solution opening steer the strategy? (no training)

Earlier tests steered with abstract signals: a trained prefix token (Stage 1, no effect) or a strategy instruction in
the prompt (lift +2.4%, Stage 2 hints). Here the start of the answer is forced to be the first sentence or two of a
real correct solution that uses strategy type t ("Place A at the origin...", "Work mod 3..."), and the model
continues. If the continuation keeps type t, especially for types the model rarely uses by itself, then prefixes
that steer strategy exist and Phase 2 can feed them into RL.

Problems (no training data, nothing from MATH-500):
  A  math_heldout: 198 MATH test L3-5 problems (Stage 1's H1 test). Openings from the solutions already generated in
     Stage 1 (same 1.5B model family, prompted with and without a type instruction, base and SFT) and from the MATH
     reference solution (human).
  B  40 of the 80 Beyond Accuracy problems (seed-0 split; the other 40 stay untouched for the final test). Openings
     from the 128-sample generations of 21 other models (off-policy text).
Steps:
  build    candidate openings: per problem and source type, up to 3 correct source solutions -> candidates.jsonl
  confirm  hint-blind judge on each candidate's full source solution; keep it if the type is confirmed
  select   per problem up to 4 types (the model's usual one first, then rarer ones), 2 openings per type
  gen      per model: none (32 samples, no opening), text (16 per type, the type's instruction in the prompt, the
           earlier baseline), open (16 per opening). Graded with Oat's boxed grader, truncated = wrong.
  judge    hint-blind type judge on every correct sample: type_full (opening + continuation) and, for open,
           type_cont (continuation only, so wording in the opening cannot decide the label)
  report   retention, lift over the model's own rate, accuracy, separation; out/phase1/report.md
All outputs in out/phase1/. scripts/phase1/run.sh runs everything."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import logging
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
SZ = Path("/data/szp6118/Multitudes")  # Saatvik's run outputs (read only)
OUT = ROOT / "out" / "phase1"
TYPES = ROOT / "data" / "types" / "types.json"
BASE = "/data/szp6118/models/Qwen2.5-Math-1.5B"
# RL model: the released Oat-Zero-1.5B (Dr. GRPO on MATH L3-5 from this base; Saatvik's plain GRPO run reproduces its
# recipe, but that run's weights are readable only by its owner)
OATZERO = str(next(Path("/data/szp6118/hf_cache/hub/models--sail--Qwen2.5-Math-1.5B-Oat-Zero/snapshots").iterdir()))
MODELS = {"base": BASE, "oatzero": OATZERO}
JUDGE_URLS = os.environ.get("JUDGE_URL", "http://localhost:8431/v1").split(",")  # comma-separated: calls alternate
HEAD = ("<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n"
        "<|im_start|>user\n")
ASSIST = "<|im_end|>\n<|im_start|>assistant\n"
ILL_POSED = {"2017AMC12A15"}
SOURCES_A = [(d, m) for d in ("h1", "h1b", "h1c") for m in ("base-none", "base-text", "real", "shuffled")]
SOURCE_KIND = {"base-none": "base", "base-text": "base", "real": "sft", "shuffled": "sft", "reference": "human"}
SOURCE_RANK = {"base": 0, "sft": 1, "human": 2, "other_model": 0}
N_NONE, N_TEXT, N_OPEN = 32, 16, 16
MAX_TYPES, PER_TYPE, CAND_PER_TYPE = 4, 2, 3
OPEN_MIN, OPEN_TARGET, OPEN_MAX = 10, 16, 96  # tokens (content part, content part, whole opening)
RARE = 0.25  # a type is rare for a problem if the model's own rate (none, correct answers) is below this
log = logging.getLogger("phase1")


def template(problem, hint=None):
    return HEAD + problem + ("\n" + hint if hint else "") + ASSIST


def rj(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def wj(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(str(path) + ".tmp", path)


def types_meta():
    return json.loads(TYPES.read_text())["types"]


# ---------------------------------------------------------------- openings
_WORDY = re.compile(r"[A-Za-z]{2,}.*[A-Za-z]{2,}|\\\(|\$")
_ROLE = re.compile(r"^\W*(user|assistant|system)\W*$", re.I)
_SENT = re.compile(r"(?<=[.!?:])\s+|\n\s*\n|\n")


def clean(text):
    """Drop the junk lines the base model sometimes emits before the solution ('\\tglfw', '📸user', '？')."""
    lines = text.lstrip().split("\n")
    while lines and (not _WORDY.search(lines[0]) or _ROLE.match(lines[0]) or "helpful assistant" in lines[0].lower()
                     or _FOREIGN.search(lines[0])):
        lines.pop(0)
    return re.sub(r"^\W*(assistant|answer)\s*:\s*", "", "\n".join(lines).strip(), flags=re.I)


_FOREIGN = re.compile(r"[Ѐ-ӿ֐-ࣿ฀-๿Ⴀ-ჿ　-鿿가-힯＀-￯]")
_JUNK = re.compile(r"(\w)\1{3,}|[A-Za-z]{25,}|helpful assistant|<\|", re.I)
_GENERIC = re.compile(r"^\W*(let'?s|let us|we|to|first|given|step|solution|answer|sure|okay|ok|alright|i)\b", re.I)
_STOP = set("the a an of to and is are be we that this for in on with by as it its find what how many which let us "
            "lets need solve problem given value number step first then so can will if".split())


def units(t):
    """Display-math blocks stay whole; other text splits into sentences and lines (separators kept)."""
    out, i = [], 0
    for m in re.finditer(r"\\\[.*?\\\]|\$\$.*?\$\$", t, re.S):
        out += [p for p in re.split(r"((?<=[.!?:])[ \t]+|\n+)", t[i:m.start()]) if p]
        out.append(m.group(0))
        i = m.end()
    return out + [p for p in re.split(r"((?<=[.!?:])[ \t]+|\n+)", t[i:]) if p]


def restates(u, pwords):
    """True if a unit adds nothing beyond the problem: mostly the problem's own words/numbers, or generic set-up."""
    w = [x for x in re.findall(r"[a-z]+|\d+", u.lower()) if x not in _STOP]
    if not w:
        return True
    new = [x for x in w if x not in pwords]
    return len(new) / len(w) < 0.3 or (bool(_GENERIC.match(u)) and len(new) < 3)


def opening(text, answer, tok, problem):
    """Start of a solution up to and including its first content (non-restating) sentences: units are added until the
    content part has >= OPEN_TARGET tokens, at most OPEN_MAX tokens in all, cut before any \\boxed and before the final
    answer (if longer than one character). None if it never gets past restating the problem, or has foreign junk."""
    t = clean(text)
    cut = [m.start() for m in [re.search(r"\\boxed", t)] if m]
    a = (answer or "").strip()
    if len(a) > 1:
        m = re.search(r"(?<![\w.])" + re.escape(a) + r"(?![\w.])", t)
        if m:
            cut.append(m.start())
    if cut:
        t = t[:min(cut)]
    pwords = set(re.findall(r"[a-z]+|\d+", problem.lower()))
    ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    out, content = "", 0
    for u in units(t):
        if not u.strip():
            out += u
            continue
        if ntok(out + u) > OPEN_MAX:
            break
        out += u
        if not restates(u, pwords):
            content += ntok(u)
        if content >= OPEN_TARGET:
            break
    out = out.rstrip()
    if content < OPEN_MIN or _FOREIGN.search(out) or _JUNK.search(out) or not re.match(r"[A-Z0-9$\\`*#(]", out):
        return None, ntok(out)
    return out, ntok(out)


def ba_split():
    ids = sorted(r["problem_id"] for r in rj(SZ / "data/processed/problems.jsonl") if r["problem_id"] not in ILL_POSED)
    random.Random(0).shuffle(ids)
    return sorted(ids[:40]), sorted(ids[40:])


def build(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    meta = {t["id"] for t in types_meta()}
    cands = []
    # ---- probe A: math_heldout
    probs = {r["problem_id"]: r for r in rj(SZ / "data/stage1/math_heldout.jsonl")}
    pool, seen = defaultdict(list), set()
    for d, m in SOURCES_A:
        f = SZ / "out/stage1" / d / f"types_{m}.jsonl"
        for r in rj(f):
            h = hashlib.md5(r["response"].encode()).hexdigest()
            if r["type"] not in meta or h in seen or r["problem_id"] not in probs:
                continue
            seen.add(h)
            pool[(r["problem_id"], r["type"])].append(
                {"source": f"{d}/{m}", "kind": SOURCE_KIND[m], "response": r["response"], "src_type": r["type"]})
    for pid, p in probs.items():
        pool[(pid, None)].append({"source": "reference", "kind": "human", "response": p["reference_solution"],
                                  "src_type": None})
    rng = random.Random(0)
    for (pid, t), xs in pool.items():
        rng.shuffle(xs)
        xs.sort(key=lambda x: SOURCE_RANK[x["kind"]])
        k = 0
        for x in xs:
            o, n = opening(x["response"], probs[pid]["answers"][0], tok, probs[pid]["problem"])
            if o is None:
                continue
            cands.append(dict(x, probe="A", pid=pid, problem=probs[pid]["problem"], answer=probs[pid]["answers"][0],
                              opening=o, open_tokens=n))
            k += 1
            if k >= CAND_PER_TYPE:
                break
    # ---- probe B: Beyond Accuracy, other models' solutions
    probe_b, test_b = ba_split()
    wj(OUT / "ba_split.jsonl", [{"probe_b": probe_b, "final_test": test_b}])
    bprobs = {r["problem_id"]: r for r in rj(SZ / "data/processed/problems.jsonl") if r["problem_id"] in probe_b}
    assign = {r["key"]: r["type"] for r in rj(SZ / "data/types/assign.jsonl")}
    bpool = defaultdict(list)
    for f in sorted((SZ / "out/generations128").glob("*.jsonl")):
        model = f.stem
        if model.startswith("qwen2.5-math-1.5b"):
            continue
        labels = {(r["problem_id"], int(r["sample"])): r["label"] for r in rj(SZ / "out/labels128" / f.name)}
        for g in rj(f):
            if g["problem_id"] not in bprobs or str(g.get("correct")) != "True":
                continue
            t = assign.get(f"{g['problem_id']}/{labels.get((g['problem_id'], int(g['sample'])))}")
            if t in meta:
                bpool[(g["problem_id"], t)].append({"source": model, "kind": "other_model", "response": g["response"],
                                                     "src_type": t})
    for (pid, t), xs in bpool.items():
        rng.shuffle(xs)
        k, used = 0, set()
        for x in xs:  # different models first
            if x["source"] in used and len({y["source"] for y in xs}) > len(used):
                continue
            o, n = opening(x["response"], bprobs[pid]["answers"][0], tok, bprobs[pid]["problem"])
            if o is None:
                continue
            used.add(x["source"])
            cands.append(dict(x, probe="B", pid=pid, problem=bprobs[pid]["problem"], answer=bprobs[pid]["answers"][0],
                              opening=o, open_tokens=n))
            k += 1
            if k >= CAND_PER_TYPE:
                break
    for i, c in enumerate(cands):
        c["cid"] = i
    wj(OUT / "candidates.jsonl", cands)
    log.info(f"{len(cands)} candidates: " + str(Counter((c['probe'], c['kind']) for c in cands)))


# ---------------------------------------------------------------- judge (HTTP, hint-blind prompt)
def judge_calls(items, threads=256):
    """items: (problem, solution) -> type ids, with the hint-blind prompt and mask (src/judge.py)."""
    import requests
    from judge import TYPE_MAX_CHARS, TYPE_PROMPT_BLIND, mask_hint_words, parse_type, type_list
    types = types_meta()
    ids, block = {t["id"] for t in types}, type_list(types)
    def up(u):
        try:
            return requests.get(u + "/models", timeout=10).ok
        except Exception:
            return False
    while not (urls := [u for u in JUDGE_URLS if up(u)]):
        log.info(f"waiting for a judge on {JUDGE_URLS}")
        time.sleep(60)
    log.info(f"judging {len(items)} on {urls}")
    sess = requests.Session()
    sess.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=threads * len(urls)))

    import queue
    import threading
    todo = queue.Queue()
    for job in enumerate(items):
        todo.put(job)
    out = [None] * len(items)

    def worker(url):
        """Pull-based: a judge that answers faster takes more jobs (a throttled GPU no longer holds the others back)."""
        while True:
            try:
                n, job = todo.get_nowait()
            except queue.Empty:
                return
            out[n] = call(url, job)

    def call(url, job):
        problem, sol = job
        msg = TYPE_PROMPT_BLIND.format(types=block, problem=template(problem),
                                       solution=mask_hint_words(sol)[-TYPE_MAX_CHARS:])
        for attempt in range(3):
            try:
                r = sess.post(url + "/chat/completions", timeout=600, json={
                    "model": "judge", "messages": [{"role": "user", "content": msg}], "temperature": 0.0,
                    "max_tokens": 80})
                return parse_type(r.json()["choices"][0]["message"]["content"], ids)[0]
            except Exception as e:
                log.warning(f"judge call failed ({attempt}): {e}")
                time.sleep(2)
        return "judge_error"

    st = time.time()
    ts = [threading.Thread(target=worker, args=(u,)) for u in urls for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log.info(f"judged {len(items)} in {time.time() - st:.0f}s")
    return out


def confirm(a):
    cands = rj(OUT / "candidates.jsonl")
    labels = judge_calls([(c["problem"], c["response"]) for c in cands])
    for c, t in zip(cands, labels):
        c["blind_type"] = t
        c["type"] = t if c["src_type"] is None else (t if t == c["src_type"] else None)
    wj(OUT / "candidates.typed.jsonl", cands)
    k = [c for c in cands if c["src_type"]]
    log.info(f"confirmed {sum(c['type'] is not None for c in k)}/{len(k)} labeled candidates")


def select(a):
    """Per problem: the type the model uses most (from the Stage 1 base-none labels for A; for B the most common
    candidate type) first, then the rarest types, up to MAX_TYPES; PER_TYPE openings per type."""
    cands = [c for c in rj(OUT / "candidates.typed.jsonl") if c["type"]]
    usual = defaultdict(Counter)
    for r in rj(SZ / "out/stage1/h1/types_base-none.jsonl"):
        usual[r["problem_id"]][r["type"]] += 1
    by = defaultdict(lambda: defaultdict(list))
    for c in cands:
        by[(c["probe"], c["pid"])][c["type"]].append(c)
    sel = []
    for (probe, pid), ts in by.items():
        u = usual[pid] if probe == "A" else Counter({t: len(v) for t, v in ts.items()})
        order = sorted(ts, key=lambda t: -u[t])
        chosen = order[:1] + sorted(order[1:], key=lambda t: u[t])[:MAX_TYPES - 1]
        for t in chosen:
            xs = sorted(ts[t], key=lambda c: SOURCE_RANK[c["kind"]])[:PER_TYPE]
            for j, c in enumerate(xs):
                sel.append({k: c[k] for k in ("probe", "pid", "problem", "answer", "opening", "open_tokens", "source",
                                               "kind", "cid")} | {"type": t, "oid": f"{probe}:{pid}:{t}:{j}"})
    wj(OUT / "openings.jsonl", sel)
    per = Counter((s["probe"], s["pid"]) for s in sel)
    log.info(f"{len(sel)} openings on {len(per)} problems; types per problem: "
             + str(Counter(len({s['type'] for s in sel if (s['probe'], s['pid']) == k}) for k in per)))


# ---------------------------------------------------------------- generation (one model per process, GPU)
def grade_one(args):
    sys.path.insert(0, "/data/szp6118/understand-r1-zero")
    from understand_r1_zero.math_grader import boxed_reward_fn
    resp, ref = args
    return boxed_reward_fn(resp, ref, fast=True)[1]


def requests_for_model():
    """One request per (problem, condition): none, text per type, open per opening."""
    sel = rj(OUT / "openings.jsonl")
    instr = {t["id"]: t["instruction"] for t in types_meta()}
    reqs, probs = [], {}
    for s in sel:
        probs[(s["probe"], s["pid"])] = s
    types_of = defaultdict(set)
    for s in sel:
        types_of[(s["probe"], s["pid"])].add(s["type"])
    for (probe, pid), s in probs.items():
        base = {"probe": probe, "pid": pid, "problem": s["problem"], "answer": s["answer"]}
        reqs.append(base | {"cond": "none", "type": None, "oid": None, "opening": "", "n": N_NONE,
                            "prompt": template(s["problem"])})
        for t in sorted(types_of[(probe, pid)]):
            reqs.append(base | {"cond": "text", "type": t, "oid": None, "opening": "", "n": N_TEXT,
                                "prompt": template(s["problem"], instr[t])})
    for s in sel:
        reqs.append({"probe": s["probe"], "pid": s["pid"], "problem": s["problem"], "answer": s["answer"],
                     "cond": "open", "type": s["type"], "oid": s["oid"], "opening": s["opening"],
                     "source": s["source"], "kind": s["kind"], "n": N_OPEN, "prompt": template(s["problem"]) + s["opening"]})
    return reqs


def gen(a):
    import multiprocessing as mp
    from vllm import LLM, SamplingParams
    reqs = requests_len() if a.set == "len" else requests_for_model()
    if a.limit:
        keep = sorted({(r["probe"], r["pid"]) for r in reqs})[: a.limit]
        reqs = [r for r in reqs if (r["probe"], r["pid"]) in set(keep)]
    llm = LLM(model=MODELS[a.model], dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=4096, seed=a.seed,
              enforce_eager=True, enable_prefix_caching=True, max_num_seqs=512)
    outs = llm.generate([r["prompt"] for r in reqs],
                        [SamplingParams(n=r["n"], temperature=1.0, top_p=1.0, max_tokens=3000) for r in reqs])
    for r, o in zip(reqs, outs):
        r["model"] = a.model
        r["cont"] = [c.text for c in o.outputs]
        r["truncated"] = [c.finish_reason == "length" for c in o.outputs]
    jobs = [(r["opening"] + c, r["answer"]) for r in reqs for c in r["cont"]]
    with mp.get_context("spawn").Pool(16) as pool:
        res = [pool.apply_async(grade_one, (j,)) for j in jobs]
        scores = []
        for x in res:
            try:
                scores.append(x.get(timeout=10))
            except Exception:
                scores.append(0.0)
    k = 0
    for r in reqs:
        r["correct"] = [bool(scores[k + j] > 0 and not r["truncated"][j]) for j in range(len(r["cont"]))]
        k += len(r["cont"])
        del r["prompt"]
    out = OUT / f"gen_{'len_' if a.set == 'len' else ''}{a.model}{'_smoke' if a.limit else ''}.jsonl"
    wj(out, reqs)
    groups = [("frac", f) for f in FRACS] if a.set == "len" else [("cond", c) for c in ("none", "text", "open")]
    for k, v in groups:
        xs = [c for r in reqs if r.get(k) == v for c in r["correct"]]
        log.info(f"{a.model} {k}={v}: {len(xs)} samples, accuracy {np.mean(xs) if xs else 0:.3f}")


# ---------------------------------------------------------------- length sweep (Phase 1b)
FRACS = [0.1, 0.25, 0.5]


def own_rates(model):
    """(probe, pid) -> Counter of types among the model's own correct answers (Phase 1 none, hint-blind judge)."""
    out = defaultdict(Counter)
    for r in rj(OUT / f"gen_{model}.typed.jsonl"):
        if r["cond"] == "none":
            out[(r["probe"], r["pid"])].update(t for t, ok in zip(r["type_full"], r["correct"]) if ok and t)
    return out


def is_rare(rates, probe, pid, t):
    c = rates[(probe, pid)]
    tot = sum(c.values())
    return (c[t] / tot if tot else 0.0) < RARE


def lengths(a):
    """Longer openings from the same source solutions: the shortest whole-unit prefix of the (cleaned, cut before
    \\boxed / the answer) source solution with at least frac of its tokens, and never shorter than the Phase 1
    opening. Only openings whose type is rare for base or Oat-Zero (usual types are kept ~90% anyway)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    cands = {c["cid"]: c for c in rj(OUT / "candidates.jsonl")}
    rates = {m: own_rates(m) for m in MODELS}
    out = []
    for s in rj(OUT / "openings.jsonl"):
        if not any(is_rare(rates[m], s["probe"], s["pid"], s["type"]) for m in MODELS):
            continue
        t = clean(cands[s["cid"]]["response"])
        cut = [m.start() for m in [re.search(r"\\boxed", t)] if m]
        ans = (s["answer"] or "").strip()
        if len(ans) > 1:
            m = re.search(r"(?<![\w.])" + re.escape(ans) + r"(?![\w.])", t)
            if m:
                cut.append(m.start())
        if cut:
            t = t[:min(cut)]
        total, short = ntok(t), ntok(s["opening"])
        for f in FRACS:
            target = max(f * total, short)
            pre = ""
            for u in units(t):
                pre += u
                if u.strip() and ntok(pre) >= target:
                    break
            pre = pre.rstrip()
            if not pre.startswith(s["opening"][:20]) or ntok(pre) >= total:
                continue  # unit split disagreed with the opening, or nothing left to continue
            out.append(dict(s, opening=pre, open_tokens=ntok(pre), frac=f, source_tokens=total,
                            oid_len=f"{s['oid']}@{f}"))
    wj(OUT / "openings_len.jsonl", out)
    log.info(f"{len(out)} length variants from {len({o['oid'] for o in out})} rare-type openings on "
             f"{len({(o['probe'], o['pid']) for o in out})} problems; tokens per frac: "
             + ", ".join(f"{f}: {np.median([o['open_tokens'] for o in out if o['frac'] == f]):.0f}" for f in FRACS))


def requests_len():
    return [{"probe": s["probe"], "pid": s["pid"], "problem": s["problem"], "answer": s["answer"], "cond": "open",
             "type": s["type"], "oid": s["oid"], "frac": s["frac"], "opening": s["opening"],
             "open_tokens": s["open_tokens"], "source": s["source"], "kind": s["kind"], "n": N_OPEN,
             "prompt": template(s["problem"]) + s["opening"]} for s in rj(OUT / "openings_len.jsonl")]


def report_len(a):
    """Rare-type retention by opening length; frac 0 = the Phase 1 opening (same openings, from gen_<model>)."""
    ids = {t["id"] for t in types_meta()}
    L = ["# Phase 1b: does a longer forced opening keep the rare strategy?", "",
         "Same rare-type openings as Phase 1, extended to the shortest whole-sentence prefix holding >= 10% / 25% / 50% "
         "of the source solution's tokens (cut before \\boxed or the answer; never shorter than the Phase 1 opening). "
         "short = the Phase 1 opening. 16 continuations each, temperature 1, hint-blind judge. Only cells whose type is "
         f"rare for that model (< {RARE:.0%} of its own correct answers on that problem).", "",
         "- **retention (cont)**: continuation alone judged; the method must show after the forced part",
         "- **retention (full)**: forced part + continuation judged; with long prefixes the forced part can decide it",
         "- **back to usual (cont)**: continuation judged as the model's own most common type on that problem",
         "- **clean**: drops openings taken from the Stage 1 SFT models' solutions; their rare-type labels look mostly "
         "wrong (retention 2-7% even with half the solution forced; hand check found e.g. a base conversion labeled "
         "trigonometric)",
         "- 95% bootstrap CIs over problems", ""]
    for model in MODELS:
        f = OUT / f"gen_len_{model}.typed.jsonl"
        if not f.exists():
            continue
        rates = own_rates(model)
        short_toks = {o["oid"]: o["open_tokens"] for o in rj(OUT / "openings.jsonl")}
        rows = [r | {"frac": 0.0, "open_tokens": short_toks[r["oid"]]} for r in rj(OUT / f"gen_{model}.typed.jsonl")
                if r["cond"] == "open"]
        keep = {r["oid"] for r in rj(f)}
        rows = [r for r in rows if r["oid"] in keep] + rj(f)
        for probe, subset in (("A", "all"), ("A", "clean"), ("B", "all")):
            title = {"all": "", "clean": ", base + human sources only (no SFT-model openings)"}[subset]
            L += [f"## {model}, probe {probe}{title}", "",
                  "| opening | median tokens | problems | retention (cont) [95% CI] | retention (full) | back to usual "
                  "(cont) | accuracy |", "|---|---|---|---|---|---|---|"]
            for frac in [0.0] + FRACS:
                per = defaultdict(lambda: [[], [], [], [], []])
                for r in rows:
                    if r["probe"] != probe or r["frac"] != frac or not is_rare(rates, probe, r["pid"], r["type"]):
                        continue
                    if subset == "clean" and r.get("kind") == "sft":
                        continue
                    p = per[r["pid"]]
                    usual = rates[(probe, r["pid"])].most_common(1)
                    usual = usual[0][0] if usual else None
                    cont = [t for t, ok in zip(r["type_cont"], r["correct"]) if ok and t in ids]
                    full = [t for t, ok in zip(r["type_full"], r["correct"]) if ok and t in ids]
                    p[3].append(np.mean(r["correct"]))
                    p[4].append(r.get("open_tokens") or 0)
                    if cont:
                        p[0].append(np.mean([t == r["type"] for t in cont]))
                        p[1].append(np.mean([t == r["type"] for t in full]) if full else np.nan)
                        p[2].append(np.mean([t == usual for t in cont]))
                x = np.array([[np.mean(v[0]), np.nanmean(v[1]) if not np.all(np.isnan(v[1])) else np.nan, np.mean(v[2]),
                               np.mean(v[3])] for v in per.values() if v[0]])
                if not len(x):
                    continue
                toks = [t for v in per.values() for t in v[4]]
                name = "short (Phase 1)" if frac == 0 else f"{int(frac * 100)}% of solution"
                L.append(f"| {name} | {np.median(toks):.0f} | {len(x)} | {x[:, 0].mean():.1%} "
                         f"[{boot(lambda i: x[i, 0].mean(), len(x))[0]:.1%}, {boot(lambda i: x[i, 0].mean(), len(x))[1]:.1%}] | "
                         f"{np.nanmean(x[:, 1]):.1%} | {x[:, 2].mean():.1%} | {x[:, 3].mean():.1%} |")
            L.append("")
    (OUT / "report_len.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def judge_gen(a):
    path = Path(a.file)
    rows = rj(path)
    items, where = [], []
    for i, r in enumerate(rows):
        r["type_full"] = [None] * len(r["cont"])
        r["type_cont"] = [None] * len(r["cont"])
        for j, (c, ok) in enumerate(zip(r["cont"], r["correct"])):
            if not ok:
                continue
            items.append((r["problem"], r["opening"] + c))
            where.append((i, j, "type_full"))
            if r["cond"] == "open":
                items.append((r["problem"], c))
                where.append((i, j, "type_cont"))
    for (i, j, key), t in zip(where, judge_calls(items)):
        rows[i][key][j] = t
    wj(str(path).replace(".jsonl", ".typed.jsonl"), rows)


# ---------------------------------------------------------------- report
def boot(stat, n, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.sort([stat(rng.integers(0, n, n)) for _ in range(B)])
    return v[int(0.025 * B)], v[int(0.975 * B)]


def ci_str(stat, n):
    lo, hi = boot(stat, n)
    return f"{stat(np.arange(n)):+.3f} [{lo:+.3f}, {hi:+.3f}]"


def analyse(rows, key):
    """Per problem: own rates from none, and for text/open the (intended type, own rate, kept, typed) cells."""
    ids = {t["id"] for t in types_meta()}
    P = defaultdict(lambda: {"none": Counter(), "acc": defaultdict(list), "cells": defaultdict(list), "sep": []})
    for r in rows:
        p = P[(r["probe"], r["pid"])]
        p["acc"][r["cond"]] += r["correct"]
        ts = [(t if t in ids else None) for t in r[key if r["cond"] == "open" else "type_full"]]
        ts = [t for t, ok in zip(ts, r["correct"]) if ok and t]
        if r["cond"] == "none":
            p["none"].update(ts)
        else:
            p["cells"][r["cond"]].append((r["type"], ts, r.get("kind"), r.get("oid")))
    return P


def stats_for(P, cond, rare=None, kind=None):
    """Arrays over problems (problems with at least one typed answer in that condition): retention, own rate of the
    intended type, accuracy (cond), accuracy (none)."""
    out = []
    for k, p in P.items():
        tot = sum(p["none"].values())
        kept = typed = own = 0.0
        cells = 0
        for t, ts, kd, _ in p["cells"].get(cond, []):
            if kind and kd != kind:
                continue
            rate = p["none"][t] / tot if tot else 0.0
            if rare is not None and (rate < RARE) != rare:
                continue
            if not ts:
                continue
            kept += sum(x == t for x in ts) / len(ts)
            own += rate
            cells += 1
        if cells:
            out.append([kept / cells, own / cells, np.mean(p["acc"][cond]), np.mean(p["acc"]["none"])])
    return np.array(out)


def separation(P):
    """Within a problem, over open answers: differ between answers from openings of different types minus differ
    between answers from the same opening."""
    out = []
    for p in P.values():
        cells = [(t, ts, o) for t, ts, _, o in p["cells"].get("open", []) if ts]
        c = cd = s = sd = 0
        for i, (t1, a1, o1) in enumerate(cells):
            for x in range(len(a1)):
                for y in range(x + 1, len(a1)):
                    s, sd = s + 1, sd + (a1[x] != a1[y])
            for t2, a2, o2 in cells[i + 1:]:
                if t1 == t2:
                    continue
                for u in a1:
                    for v in a2:
                        c, cd = c + 1, cd + (u != v)
        if c and s:
            out.append([cd, c, sd, s])
    return np.array(out, dtype=float)


def report(a):
    L = ["# Phase 1: do forced solution openings steer the strategy?", "",
         "No training. Each opening is the start of a solution up to its first non-restating sentences (at least 10 new tokens, at most 96 in all, cut before \\boxed or the answer) of a "
         "correct solution whose type the hint-blind judge confirmed. The model continues from it (16 samples, "
         "temperature 1). none = 32 samples with no opening; text = the type's instruction in the prompt (the earlier "
         "approach). Types of correct answers by the hint-blind judge.", "",
         "- **retention**: share of correct answers whose type is the intended one (averaged over openings, then problems)",
         "- **lift**: retention minus the model's own rate of that type on that problem (from none)",
         f"- **rare**: types the model uses in under {RARE:.0%} of its own correct answers to that problem",
         "- open (cont) judges the continuation only, so the opening's own wording cannot decide the label",
         "- 95% bootstrap CIs over problems", "",
         "Go rule (set before running): rare-type retention >= 50% (open, cont) and accuracy drop <= 5 points.", ""]
    for f in sorted(OUT.glob("gen_*.typed.jsonl")):
        if "smoke" in f.name and not a.smoke:
            continue
        rows = rj(f)
        model = f.stem.replace("gen_", "").replace(".typed", "")
        for probe in ("A", "B"):
            rs = [r for r in rows if r["probe"] == probe]
            if not rs:
                continue
            L += [f"## {model}, probe {probe} ({'math_heldout' if probe == 'A' else 'Beyond Accuracy 40'}, "
                  f"{len({r['pid'] for r in rs})} problems)", "",
                  "| condition | types | problems | retention | own rate | lift [95% CI] | accuracy | accuracy none |",
                  "|---|---|---|---|---|---|---|---|"]
            for label, cond, key in (("text (instruction)", "text", "type_full"), ("open (full)", "open", "type_full"),
                                     ("open (cont)", "open", "type_cont")):
                P = analyse(rs, key)
                for rare, rl in ((None, "all"), (True, "rare"), (False, "usual")):
                    x = stats_for(P, cond, rare)
                    if not len(x):
                        continue
                    L.append(f"| {label} | {rl} | {len(x)} | {x[:, 0].mean():.1%} | {x[:, 1].mean():.1%} | "
                             f"{ci_str(lambda i: x[i, 0].mean() - x[i, 1].mean(), len(x))} | {x[:, 2].mean():.1%} | "
                             f"{x[:, 3].mean():.1%} |")
            P = analyse(rs, "type_cont")
            if probe == "A":
                L += ["", "By source of the opening (open, cont, rare types):", "", "| source | problems | retention | lift |",
                      "|---|---|---|---|"]
                for kd in ("base", "sft", "human"):
                    x = stats_for(P, "open", True, kd)
                    if len(x):
                        L.append(f"| {kd} | {len(x)} | {x[:, 0].mean():.1%} | {x[:, 0].mean() - x[:, 1].mean():+.1%} |")
            s = separation(P)
            if len(s):
                st = lambda i: s[i, 0].sum() / s[i, 1].sum() - s[i, 2].sum() / s[i, 3].sum()
                L += ["", f"Separation (open, cont): cross-type minus same-opening differ = {ci_str(st, len(s))} "
                          f"over {len(s)} problems.", ""]
            # paired: open(cont) lift minus text lift on rare types
            Pt, Po = analyse(rs, "type_full"), P
            pair = []
            for k in Po:
                xo, xt = stats_for({k: Po[k]}, "open", True), stats_for({k: Pt[k]}, "text", True)
                if len(xo) and len(xt):
                    pair.append([xo[0, 0] - xo[0, 1], xt[0, 0] - xt[0, 1]])
            if pair:
                pr = np.array(pair)
                L += [f"Rare types, open (cont) lift minus text lift, same problems: "
                      f"{ci_str(lambda i: pr[i, 0].mean() - pr[i, 1].mean(), len(pr))} over {len(pr)} problems.", ""]
            go = stats_for(P, "open", True)
            if len(go):
                acc_drop = go[:, 3].mean() - go[:, 2].mean()
                L += [f"**Go check ({model}, {probe})**: rare retention {go[:, 0].mean():.1%} (need >= 50%), accuracy "
                      f"drop {acc_drop * 100:+.1f} points (need <= 5) -> "
                      f"{'GO' if go[:, 0].mean() >= 0.5 and acc_drop <= 0.05 else 'NO-GO'}", ""]
    (OUT / ("report_smoke.md" if a.smoke else "report.md")).write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%b %d %H:%M")
    try:
        import setproctitle
        setproctitle.setproctitle(f"Seungkyu-phase1-{sys.argv[1]}")
    except ImportError:
        pass
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("build", "confirm", "select", "lengths", "report_len"):
        sub.add_parser(c)
    g = sub.add_parser("gen")
    g.add_argument("--model", choices=list(MODELS), required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--limit", type=int, default=0, help="first N problems only (smoke test)")
    g.add_argument("--set", choices=["main", "len"], default="main", help="len: the length-sweep openings")
    j = sub.add_parser("judge")
    j.add_argument("file")
    r = sub.add_parser("report")
    r.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"build": build, "confirm": confirm, "select": select, "gen": gen, "judge": judge_gen, "report": report,
     "lengths": lengths, "report_len": report_len}[a.cmd](a)


if __name__ == "__main__":
    main()
