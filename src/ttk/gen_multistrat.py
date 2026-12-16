"""Idea 1, step 1 (Dec 2): multi-strategy solutions for the SFT warm start.

For every MATH train problem (levels 3-5, data/stage1/math_train.jsonl) and each of the 4 hint strategies
(direct_computation, brute_force, coordinate_geometry, casework_enumeration), Qwen3.5-27B (thinking off) writes 2
solutions that use that strategy, or says NOT_APPLICABLE. Grading and judge filtering come in step 2.
Talks to the vLLM servers in $URLS (comma-separated, started by scripts/ttk/gen.sh). Resumable: (problem, strategy)
pairs already in the output are skipped.
  python src/ttk/gen_multistrat.py [--limit N]   -> out/idea1/multistrat.jsonl"""
import argparse
import concurrent.futures as cf
import json
import os
import threading
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "idea1" / "multistrat.jsonl"
STRATS = ["direct_computation", "brute_force", "coordinate_geometry", "casework_enumeration"]
PROMPT = ("Solve the following math problem using this strategy: {name}. {definition}\n\n"
          "If this strategy cannot reasonably be used for this problem, reply with exactly NOT_APPLICABLE and nothing "
          "else. Otherwise, write a clear step-by-step solution whose steps really use this strategy (do not just "
          "mention it), and put the final answer within \\boxed{{}}.\n\nProblem:\n{problem}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--types-file", default=None, help="Option C (Dec 12): data/optc/applicable.jsonl, per-problem types")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out)
    urls = os.environ.get("URLS", "http://localhost:8420/v1").split(",")
    types = {t["id"]: t for t in json.load(open(ROOT / "data" / "types" / "types.json"))["types"]}
    probs = [json.loads(l) for l in open(ROOT / "data" / "stage1" / "math_train.jsonl")][: a.limit or None]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        for l in open(OUT):
            r = json.loads(l)
            done.add((r["problem_id"], r["strategy"]))
    if a.types_file:  # Option C: each problem's own fitting types; the old 4-strategy generations are reused
        fit = {r["problem_id"]: r["types"] for r in map(json.loads, open(a.types_file)) if r["split"] == "train"}
        old = ROOT / "out" / "idea1" / "multistrat.jsonl"
        if not done and old.exists() and OUT != old:
            with open(OUT, "a") as f:
                for l in open(old):
                    r = json.loads(l)
                    if r["strategy"] in fit.get(r["problem_id"], []):
                        f.write(l if l.endswith("\n") else l + "\n")
                        done.add((r["problem_id"], r["strategy"]))
            print(f"reused {len(done)} (problem, strategy) pairs from {old}", flush=True)
        jobs = [(p, s) for p in probs for s in fit.get(p["problem_id"], []) if (p["problem_id"], s) not in done]
    else:
        jobs = [(p, s) for p in probs for s in STRATS if (p["problem_id"], s) not in done]
    print(f"{len(jobs)} (problem, strategy) jobs to do, {len(done)} already done", flush=True)
    lock, sess = threading.Lock(), requests.Session()
    sess.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=a.threads))
    fout = open(OUT, "a")

    def one(k_job):
        k, (p, s) = k_job
        t = types[s]
        msg = PROMPT.format(name=t["name"], definition=t["definition"], problem=p["problem"])
        for attempt in range(3):
            try:
                r = sess.post(urls[k % len(urls)] + "/chat/completions", timeout=1800, json={
                    "model": "judge", "messages": [{"role": "user", "content": msg}], "n": a.n,
                    "temperature": 0.8, "top_p": 0.95, "max_tokens": 3000}).json()
                outs = [c["message"]["content"] for c in r["choices"]]
                fins = [c.get("finish_reason") for c in r["choices"]]
                break
            except Exception as e:
                print(f"retry {p['problem_id']} {s}: {e}", flush=True)
                time.sleep(5)
        else:
            return
        row = {"problem_id": p["problem_id"], "problem": p["problem"], "answers": p["answers"],
               "contest": p.get("contest"), "strategy": s, "responses": outs, "finish": fins}
        with lock:
            fout.write(json.dumps(row) + "\n")
            fout.flush()

    st = time.time()
    with cf.ThreadPoolExecutor(a.threads) as pool:
        for i, _ in enumerate(pool.map(one, enumerate(jobs)), 1):
            if i % 500 == 0:
                print(f"{i}/{len(jobs)} done, {(time.time() - st) / 60:.0f} min", flush=True)
    print(f"all done in {(time.time() - st) / 60:.0f} min -> {OUT}", flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("Saatvik-idea1-gen")
    main()
