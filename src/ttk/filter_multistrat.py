"""Idea 1, step 2 (Dec 3): keep only correct multi-strategy solutions whose strategy the judge confirms.

Input out/idea1/multistrat.jsonl (step 1). For each solution: drop NOT_APPLICABLE and truncated ones, grade the boxed
answer with Oat's grader, then label correct ones with the HINT-BLIND type judge (strategy wording masked, "label the
method that produces the answer"), so a solution that only names its strategy is not kept. Kept = judged type equals
the requested strategy.
  python src/ttk/filter_multistrat.py      # needs a judge on $JUDGE_URL (scripts/ttk/filter.sh starts one)
Outputs: out/idea1/judged.jsonl (every correct solution with its judged type), out/idea1/filter.md (counts)."""
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from judge import TYPE_MAX_CHARS, TYPE_PROMPT_BLIND, mask_hint_words, parse_type, type_list  # noqa: E402

D = Path(os.environ.get("FILTER_DIR", ROOT / "out/idea1"))  # Option C (Dec 12): FILTER_DIR=out/optc
IN, OUT, REPORT = D / "multistrat.jsonl", D / "judged.jsonl", D / "filter.md"
URLS = os.environ.get("JUDGE_URL", "http://localhost:8422/v1").split(",")  # comma-separated: round-robin


def grade(args):
    from understand_r1_zero.math_grader import boxed_reward_fn
    resp, answers = args
    try:
        return any(boxed_reward_fn(resp, a, fast=True)[1] > 0 for a in answers)
    except Exception:
        return False


def main():
    import requests
    rows = [json.loads(l) for l in open(IN)]
    types = json.load(open(ROOT / "data/types/types.json"))["types"]
    ids, block = {t["id"] for t in types}, type_list(types)
    cands = [(r, j, t) for r in rows for j, (t, f) in enumerate(zip(r["responses"], r["finish"]))
             if f != "length" and not t.strip().startswith("NOT_APPLICABLE") and "\\boxed" in t]
    st = time.time()
    with mp.get_context("spawn").Pool(32) as pool:
        res = [pool.apply_async(grade, ((t, r["answers"]),)) for r, _, t in cands]
        ok = []
        for x in res:
            try:
                ok.append(x.get(timeout=20))
            except Exception:
                ok.append(False)
    correct = [c for c, k in zip(cands, ok) if k]
    print(f"{len(cands)} gradable, {len(correct)} correct ({time.time() - st:.0f}s); judging", flush=True)

    sess = requests.Session()
    sess.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=96))

    def judge(c):
        r, j, t = c
        URL = URLS[hash((r["problem_id"], r["strategy"], j)) % len(URLS)]
        msg = TYPE_PROMPT_BLIND.format(types=block, problem=r["problem"], solution=mask_hint_words(t)[-TYPE_MAX_CHARS:])
        for _ in range(3):
            try:
                out = sess.post(URL + "/chat/completions", timeout=600, json={
                    "model": "judge", "messages": [{"role": "user", "content": msg}], "temperature": 0.0,
                    "max_tokens": 80}).json()
                return parse_type(out["choices"][0]["message"]["content"], ids)[0]
            except Exception:
                time.sleep(2)
        return "judge_error"

    with open(OUT, "w") as f, cf.ThreadPoolExecutor(96) as pool:
        for k, ((r, j, t), ty) in enumerate(zip(correct, pool.map(judge, correct)), 1):
            f.write(json.dumps({"problem_id": r["problem_id"], "strategy": r["strategy"], "sample": j,
                                "judged": ty, "kept": ty == r["strategy"], "response": t}) + "\n")
            if k % 2000 == 0:
                print(f"judged {k}/{len(correct)}, {(time.time() - st) / 60:.0f} min", flush=True)

    judged = [json.loads(l) for l in open(OUT)]
    by = defaultdict(set)
    for x in judged:
        if x["kept"]:
            by[x["problem_id"]].add(x["strategy"])
    L = ["# Idea 1 step 2: filtered multi-strategy solutions", "",
         f"{sum(len(r['responses']) for r in rows)} solutions -> {len(cands)} gradable (not truncated, not "
         f"NOT_APPLICABLE, boxed) -> {len(correct)} correct -> {sum(x['kept'] for x in judged)} kept (hint-blind "
         "judge agrees with the requested strategy).", "", "| strategy | correct | kept | kept share |", "|---|---|---|---|"]
    cs, ks = Counter(x["strategy"] for x in judged), Counter(x["strategy"] for x in judged if x["kept"])
    for s in cs:
        L.append(f"| {s} | {cs[s]} | {ks[s]} | {ks[s] / max(cs[s], 1):.0%} |")
    hist = Counter(len(v) for v in by.values())
    L += ["", "Problems by number of confirmed strategies: " +
          ", ".join(f"{k}: {hist[k]}" for k in sorted(hist)) + f" (of {len(set(r['problem_id'] for r in rows))})", "",
          "Most common judged types when not kept: " +
          ", ".join(f"{a} -> {b} ({n})" for (a, b), n in
                    Counter((x["strategy"], x["judged"]) for x in judged if not x["kept"]).most_common(6))]
    REPORT.write_text("\n".join(L) + "\n")
    print(REPORT.read_text(), flush=True)


if __name__ == "__main__":
    import setproctitle
    setproctitle.setproctitle("Saatvik-idea1-filter")
    main()
