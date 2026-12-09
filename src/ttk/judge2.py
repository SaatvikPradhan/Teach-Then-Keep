"""Second judge family (Dec 7, reviewer point): re-label every correct MATH-500 text answer from the Idea 1 eval with
Gemma-4-26B-A4B-it (Google; not Qwen), using the SAME hint-blind prompt and hint-word masking as the Qwen3.5-27B judge.
Then recompute differ (plain), cross - same and adherence (hints) per model, the paired CIs ours vs each, and the
agreement with the Qwen labels.
  label (1 GPU, offline vLLM):  CUDA_VISIBLE_DEVICES=4 /data/szp6118/conda-envs/cbd/bin/python src/ttk/judge2.py label
  report (CPU):                 /data/szp6118/conda-envs/cbd/bin/python src/ttk/judge2.py report   -> out/idea1/judge2.md
Labels: out/idea1/eval/<model>_text_<mode>.judge2.jsonl (field 'type', None for wrong answers)."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from judge import TYPE_MAX_CHARS, TYPE_PROMPT_BLIND, mask_hint_words, parse_type, type_list  # noqa: E402

EV = ROOT / "out/idea1/eval"
OUT = ROOT / "out/idea1/judge2.md"
GEMMA = "/data/szp6118/hf_cache/gemma-4-26B-A4B-it"
MODELS = ["base", "grpo", "sft", "A", "E1", "E2", "B", "D", "A2", "B2"]
NAMES = {"base": "Base", "grpo": "GRPO from base", "sft": "SFT", "A": "SFT->GRPO", "E1": "SFT->GRPO+KL",
         "E2": "SFT->unlikeliness", "B": "Ours", "D": "Ours, 25% unhinted", "A2": "SFT->GRPO (seed 2)",
         "B2": "Ours (seed 2)"}
STRATS = ["direct_computation", "brute_force", "coordinate_geometry", "casework_enumeration"]
TYPES = json.load(open(ROOT / "data/types/types.json"))["types"]
IDS = {t["id"] for t in TYPES}


def files():
    for m in MODELS:
        for mode in ("plain", "hints"):
            src = EV / f"{m}_text_{mode}.jsonl"
            if src.exists():
                yield m, mode, src, EV / f"{m}_text_{mode}.judge2.jsonl"


def label():
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ.setdefault("VLLM_PROCESS_NAME_PREFIX", "Saatvik")
    if os.path.exists("/usr/bin/gcc"):
        os.environ["CC"] = "/usr/bin/gcc"
    os.environ["PATH"] = os.path.dirname(sys.executable) + ":" + os.environ.get("PATH", "")
    import setproctitle
    setproctitle.setproctitle("Saatvik-judge2-gemma")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(GEMMA)
    llm = LLM(model=GEMMA, max_model_len=8192, gpu_memory_utilization=0.9, seed=0,
              limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0})
    sp = SamplingParams(temperature=0, max_tokens=80)
    block = type_list(TYPES)
    for m, mode, src, dst in files():
        if dst.exists():
            continue
        rows = [json.loads(l) for l in open(src)]
        prompts, where = [], []
        for i, r in enumerate(rows):
            r["type"] = [None] * len(r["response"])
            for j, (resp, c) in enumerate(zip(r["response"], r["correct"])):
                if c:
                    msg = TYPE_PROMPT_BLIND.format(types=block, problem=r["problem"],
                                                   solution=mask_hint_words(resp)[-TYPE_MAX_CHARS:])
                    # keep the prompt inside the context: cut the solution from the front if needed
                    ids = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=True,
                                                  add_generation_prompt=True, enable_thinking=False)
                    if len(ids) > 8000:
                        cut = mask_hint_words(resp)[-(TYPE_MAX_CHARS // 2):]
                        msg = TYPE_PROMPT_BLIND.format(types=block, problem=r["problem"], solution=cut)
                    prompts.append(tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                                           add_generation_prompt=True, enable_thinking=False))
                    where.append((i, j))
        st = time.time()
        outs = llm.generate(prompts, sp)
        for (i, j), o in zip(where, outs):
            rows[i]["type"][j] = parse_type(o.outputs[0].text, IDS)[0]
        for r in rows:
            r.pop("response", None)
        tmp = str(dst) + ".tmp"
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, dst)
        print(f"judge2: {dst.name}: {len(prompts)} answers in {(time.time() - st) / 60:.1f} min", flush=True)


def stats(rows):
    """Per problem [pairs, differ, cross pairs, cross differ, same pairs, same differ]; adherence per hint."""
    out, adh = [], {h: [0, 0] for h in range(4)}
    for r in rows:
        ok = [j for j, (c, t) in enumerate(zip(r["correct"], r["type"])) if c and t in IDS]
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
        out.append([p, d, c, cd, s, sd])
    return np.array(out, dtype=float), adh


differ = lambda a, idx: a[idx, 1].sum() / max(a[idx, 0].sum(), 1)
cms = lambda a, idx: a[idx, 3].sum() / max(a[idx, 2].sum(), 1) - a[idx, 5].sum() / max(a[idx, 4].sum(), 1)


def ci(a, b, f, reps=2000):
    rng = np.random.default_rng(0)
    n = len(a)
    vals = [f(a, idx) - f(b, idx) for idx in (rng.integers(0, n, n) for _ in range(reps))]
    allx = np.arange(n)
    return f"{f(a, allx) - f(b, allx):+.3f} [{np.percentile(vals, 2.5):+.3f}, {np.percentile(vals, 97.5):+.3f}]"


def load(p):
    return sorted((json.loads(l) for l in open(p)), key=lambda r: r["pid"]) if p.exists() else None


def kappa(x, y):
    labs = sorted(set(x) | set(y))
    po = np.mean([a == b for a, b in zip(x, y)])
    pe = sum((x.count(l) / len(x)) * (y.count(l) / len(y)) for l in labs)
    return po, (po - pe) / (1 - pe)


def report():
    S, agree = {}, {}
    for m, mode, src, dst in files():
        g = load(dst)
        if g is None:
            continue
        S[m, mode] = stats(g)
        q = load(EV / f"{m}_text_{mode}.blind.jsonl")
        if q:
            x, y = [], []
            for rg, rq in zip(g, q):
                for tg, tq, c in zip(rg["type"], rq["type"], rg["correct"]):
                    if c and tg in IDS and tq in IDS:
                        x.append(tg)
                        y.append(tq)
            agree[m, mode] = (len(x), *kappa(x, y))
    models = [m for m in MODELS if (m, "plain") in S]
    L = ["# Second judge family: Gemma-4-26B-A4B-it (hint-blind prompt, same masking)", "",
         "MATH-500, same answers as out/idea1/eval.md, re-labeled. Differ on plain prompts; cross - same and adherence "
         "(direct / brute force / coordinates / casework) under hints. Agreement = exact match with the Qwen3.5-27B "
         "hint-blind label on correct answers both judges labeled.", "",
         "| model | differ (plain) | cross - same | adherence | agree plain (n, %, kappa) | agree hints |",
         "|---|---|---|---|---|---|"]
    for m in models:
        a, _ = S[m, "plain"]
        h = S.get((m, "hints"))
        cs = f"{cms(h[0], np.arange(len(h[0]))):+.3f}" if h else "-"
        adh = " / ".join(f"{100 * v[1] / max(v[0], 1):.0f}%" for v in h[1].values()) if h else "-"
        ag = lambda k: (f"{agree[k][0]}, {100 * agree[k][1]:.1f}%, {agree[k][2]:.3f}" if k in agree else "-")
        L.append(f"| {NAMES[m]} | {differ(a, np.arange(len(a))):.3f} | {cs} | {adh} | {ag((m, 'plain'))} | "
                 f"{ag((m, 'hints'))} |")
    if ("B", "plain") in S:
        L += ["", "## Ours minus each (paired bootstrap 95% CI over problems)", "",
              "| vs | differ (plain) | cross - same |", "|---|---|---|"]
        for m in models:
            if m == "B":
                continue
            d = ci(S["B", "plain"][0], S[m, "plain"][0], differ)
            c = ci(S["B", "hints"][0], S[m, "hints"][0], cms) if (m, "hints") in S and ("B", "hints") in S else "-"
            L.append(f"| {NAMES[m]} | {d} | {c} |")
    OUT.write_text("\n".join(L) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    {"label": label, "report": report}[sys.argv[1]]()
