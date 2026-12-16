"""Option C, step 1 (Dec 12): which of the 21 strategy types fit each problem.

For every MATH train problem (levels 3-5, data/stage1/math_train.jsonl) and every MATH-500 problem, and the RL prompts not in MATH train, Qwen3.5-27B
(thinking off) lists the types from data/types/types.json that could be the main strategy of a correct, complete
solution. These lists replace the fixed 4 strategies: each problem gets its own hints (generation, SFT, RL, eval).
Talks to the vLLM servers in $URLS (comma-separated). Resumable.
  python src/ttk/applicable.py [--limit N]   -> data/optc/applicable.jsonl, data/optc/applicable.md"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/optc/applicable.jsonl"
REPORT = ROOT / "data/optc/applicable.md"
MAX_TYPES = 6
PROMPT = ("Below is a competition math problem and a list of solution strategy types.\n\n"
          "Strategy types:\n{types}\n\nProblem:\n{problem}\n\n"
          "List every strategy type that could reasonably be the main strategy of a correct, complete solution to this "
          "problem: a solver who uses it as the key move can reach the answer without awkward detours. Do not list a "
          "type that would only appear as a minor step or a final check. Most problems allow 1 to 4 types. Order them "
          "from most to least natural. Return ONLY JSON: {{\"types\": [\"<id>\", ...]}}")


def load_problems():
    probs = [dict(json.loads(l), split="train") for l in open(ROOT / "data/stage1/math_train.jsonl")]
    from datasets import load_from_disk  # the MATH-500 copy the evaluation uses (src/mindset/ckpt_eval.py); pid = row
    for i, r in enumerate(load_from_disk("/data/szp6118/understand-r1-zero/datasets/evaluation_suite")["math"]):
        probs.append({"problem_id": f"math500/{i}", "problem": r["problem"], "answers": [r["answer"]],
                      "split": "math500"})
    # the RL prompt set (Oat-Zero MATH levels 3-5, 8,523; overlaps MATH train): id = rl/<row>, matched by problem text
    seen = {p["problem"].strip() for p in probs if p["split"] == "train"}
    for i, r in enumerate(load_from_disk("/data/szp6118/understand-r1-zero/datasets/train/math_lvl3to5_8k")["train"]):
        if r["problem"].strip() not in seen:
            probs.append({"problem_id": f"rl/{i}", "problem": r["problem"], "answers": [r["answer"]], "split": "rl"})
    return probs


def parse(text, ids):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        got = json.loads(m.group(0))["types"] if m else []
    except Exception:
        got = re.findall(r'"([a-z_]+)"', text)
    out = []
    for t in got:
        if t in ids and t not in out:
            out.append(t)
    return out[:MAX_TYPES]


def report():
    rows = [json.loads(l) for l in open(OUT)]
    L = ["# Option C: fitting strategy types per problem", ""]
    for split in ("train", "rl", "math500"):
        rs = [r for r in rows if r["split"] == split]
        if not rs:
            continue
        n = Counter(min(len(r["types"]), 5) for r in rs)
        L += [f"## {split} ({len(rs)} problems)", "",
              "Types per problem: " + ", ".join(f"{k}{'+' if k == 5 else ''}: {n[k]}" for k in sorted(n)),
              f"Mean {sum(len(r['types']) for r in rs) / len(rs):.2f}; problems with >= 2 types: "
              f"{sum(len(r['types']) >= 2 for r in rs) / len(rs):.0%}", "",
              "| type | problems |", "|---|---|"]
        c = Counter(t for r in rs for t in r["types"])
        L += [f"| {t} | {k} |" for t, k in c.most_common()]
        L += [""]
    REPORT.write_text("\n".join(L) + "\n")
    print(REPORT.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report()
    urls = os.environ.get("URLS", "http://localhost:8431/v1").split(",")
    types = json.load(open(ROOT / "data/types/types.json"))["types"]
    ids = {t["id"] for t in types}
    block = "\n".join(f"- {t['id']}: {t['name']}. {t['definition']}" for t in types)
    probs = load_problems()
    if a.limit:
        probs = probs[: a.limit] + [p for p in probs if p["split"] == "math500"][: a.limit]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["problem_id"] for l in open(OUT)} if OUT.exists() else set()
    jobs = [p for p in probs if p["problem_id"] not in done]
    print(f"{len(jobs)} problems to do, {len(done)} already done", flush=True)
    lock, sess = threading.Lock(), requests.Session()
    sess.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=a.threads))
    fout = open(OUT, "a")

    def one(k_p):
        k, p = k_p
        msg = PROMPT.format(types=block, problem=p["problem"])
        for _ in range(3):
            try:
                r = sess.post(urls[k % len(urls)] + "/chat/completions", timeout=600, json={
                    "model": "judge", "messages": [{"role": "user", "content": msg}], "temperature": 0.0,
                    "max_tokens": 200}).json()
                got = parse(r["choices"][0]["message"]["content"], ids)
                break
            except Exception as e:
                print(f"retry {p['problem_id']}: {e}", flush=True)
                time.sleep(5)
        else:
            return
        with lock:
            fout.write(json.dumps({"problem_id": p["problem_id"], "split": p["split"], "types": got,
                                   "problem": p["problem"]}) + "\n")
            fout.flush()

    st = time.time()
    with cf.ThreadPoolExecutor(a.threads) as pool:
        for i, _ in enumerate(pool.map(one, enumerate(jobs)), 1):
            if i % 1000 == 0:
                print(f"{i}/{len(jobs)} done, {(time.time() - st) / 60:.0f} min", flush=True)
    fout.close()
    report()


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("Saatvik-optc-applicable")
    main()
