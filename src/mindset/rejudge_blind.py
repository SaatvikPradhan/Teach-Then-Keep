"""Hint-blind re-judge of the step-200 hints answers (Nov 28; follows out/stage2/hint_check.md).

The λ 2 model repeats its hint's wording in 90-96% of answers and the strategy judge partly labels the wording. This
re-labels the same correct answers with two changes, applied identically to every model:
  1. mask: the hints' own phrases ("listing or checking all possible cases exhaustively", "coordinate system",
     "disjoint cases", "standard formulas", ...) are replaced by "[method]" in the answer. The maths stays, so real
     casework (Case 1, Case 2, ...) or real coordinates ((0,0), (4,0), ...) are still visible.
  2. prompt: the judge is told the solver may have been asked to use a method and may claim to use it, and to label
     the method whose steps actually produce the final answer, ignoring claims and checks after the answer is found.
Sanity check: the same judge setup on plain GRPO's no-hint answers (first 100 problems) should mostly agree with the
original labels, so the prompt change by itself does not move labels.

  python src/mindset/rejudge_blind.py run      # needs a judge on $JUDGE_URL (scripts/mindset/rejudge_blind.sh starts one)
  python src/mindset/rejudge_blind.py report   # out/stage2/ckpt_eval_blind.md from whatever is judged
Outputs: out/stage2/ckpt_eval_blind/<stem>.typed.jsonl (with "type_old" kept), report out/stage2/ckpt_eval_blind.md."""
import concurrent.futures as cf
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ckpt_eval import EV, NAMES, S2, TYPES, boot_ci, judge_up, per_problem, template  # noqa: E402

OUT = S2 / "ckpt_eval_blind"
REPORT = S2 / "ckpt_eval_blind.md"
URL = os.environ.get("JUDGE_URL", "http://localhost:8419/v1")
FILES = ["iv_full_l2_s200_hints", "i_grpo_s200_hints", "iv_full_s200_hints", "i_grpo_s200_plain",
         "iv_full_l2_blind_s200_hints"]  # in run order; the last added Nov 30 (scripts/mindset/eval_blind.sh)
SANITY_PROBLEMS = 100  # plain file: first 100 problems only
HINT_TYPE = {1: "brute_force", 2: "coordinate_geometry", 3: "casework_enumeration"}
log = logging.getLogger("rejudge_blind")

from judge import TYPE_PROMPT_BLIND, mask_hint_words as mask  # noqa: E402  (shared with train_mindset.py --blind_judge)


def prompt_template():
    return TYPE_PROMPT_BLIND


def judge(stem, threads=96):
    import requests
    from judge import TYPE_MAX_CHARS, parse_type, type_list
    types = json.loads(TYPES.read_text())["types"]
    ids, block, tmpl = {t["id"] for t in types}, type_list(types), prompt_template()
    rows = [json.loads(l) for l in open(EV / f"{stem}.typed.jsonl")]
    if stem.endswith("_plain"):
        rows = [r for r in rows if r["pid"] < SANITY_PROBLEMS]
    sess = requests.Session()
    sess.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=threads))

    def call(job):
        problem, resp = job
        msg = tmpl.format(types=block, problem=template(problem), solution=mask(resp)[-TYPE_MAX_CHARS:])
        for attempt in range(3):
            try:
                r = sess.post(URL + "/chat/completions", timeout=600, json={
                    "model": "judge", "messages": [{"role": "user", "content": msg}], "temperature": 0.0,
                    "max_tokens": 80})
                return parse_type(r.json()["choices"][0]["message"]["content"], ids)[0]
            except Exception as e:
                log.warning(f"judge call failed ({attempt}): {e}")
                time.sleep(2)
        return "judge_error"

    jobs, where = [], []
    for i, r in enumerate(rows):
        r["type_old"], r["type"] = r["type"], [None] * len(r["response"])
        for j, (resp, c) in enumerate(zip(r["response"], r["correct"])):
            if c:
                jobs.append((r["problem"], resp))
                where.append((i, j))
    st = time.time()
    with cf.ThreadPoolExecutor(threads) as pool:
        for (i, j), t in zip(where, pool.map(call, jobs)):
            rows[i]["type"][j] = t
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{stem}.typed.jsonl"
    with open(str(out) + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(str(out) + ".tmp", out)
    log.info(f"judged {stem}: {len(jobs)} answers in {time.time() - st:.0f}s")


def stats(rows, ids, key):
    rows = [dict(r, type=r[key]) for r in rows]
    return per_problem(rows, ids)


def report():
    ids = {t["id"] for t in json.loads(TYPES.read_text())["types"]}
    done = {s: sorted((json.loads(l) for l in open(OUT / f"{s}.typed.jsonl")), key=lambda r: r["pid"])
            for s in FILES if (OUT / f"{s}.typed.jsonl").exists()}
    if not done:
        return
    L = ["# Hint-blind re-judge, step 200 (Nov 28)", "",
         "Same correct answers as out/stage2/ckpt_eval.md, re-labeled with the hints' phrases masked in the answer and a "
         "judge note to label the method that produces the answer, ignoring claims and after-the-fact checks "
         "(src/mindset/rejudge_blind.py). old = original labels, blind = new labels. differ = share of pairs of correct "
         "answers to the same problem whose types differ. vs GRPO: 95% paired bootstrap CI over problems.", ""]
    hints = [s for s in FILES if s.endswith("_hints") and s in done]
    if hints:
        L += ["## With hints", "", "| run | labels | differ | types per problem | top type | differ vs GRPO [95% CI] | "
              "cross - same [95% CI] |", "|---|---|---|---|---|---|---|"]
        for s in hints:
            run = s.split("_s200")[0]
            for key, name in (("type_old", "old"), ("type", "blind")):
                a = stats(done[s], ids, key)
                n, has = len(a), a[:, 7] > 0
                fd = lambda x, idx: x[idx, 5].sum() / max(x[idx, 4].sum(), 1)
                vs = "-"
                if run != "i_grpo" and "i_grpo_s200_hints" in done:
                    ref = stats(done["i_grpo_s200_hints"], ids, key)
                    if len(ref) == n:
                        lo, hi = boot_ci(lambda idx: fd(a, idx) - fd(ref, idx), n)
                        vs = f"{fd(a, np.arange(n)) - fd(ref, np.arange(n)):+.3f} [{lo:+.3f}, {hi:+.3f}]"
                cms = lambda idx: a[idx, 9].sum() / max(a[idx, 8].sum(), 1) - a[idx, 11].sum() / max(a[idx, 10].sum(), 1)
                lo, hi = boot_ci(cms, n)
                L.append(f"| {NAMES[run]} | {name} | {fd(a, np.arange(n)):.3f} | {a[has, 3].mean():.2f} | "
                         f"{a[:, 6].sum() / max(a[:, 7].sum(), 1):.0%} | {vs} | "
                         f"{cms(np.arange(n)):+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        L += ["", "Share of correct answers given the hint's own strategy type, per hint:", "",
              "| run | labels | hint 1 → brute force | hint 2 → coordinate geometry | hint 3 → casework |",
              "|---|---|---|---|---|"]
        for s in hints:
            for key, name in (("type_old", "old"), ("type", "blind")):
                cells = []
                for h, t in HINT_TYPE.items():
                    xs = [ty for r in done[s] for hh, c, ty in zip(r["hint"], r["correct"], r[key]) if hh == h and c]
                    cells.append(f"{xs.count(t) / max(len(xs), 1):.0%}")
                L.append(f"| {NAMES[s.split('_s200')[0]]} | {name} | " + " | ".join(cells) + " |")
        L.append("")
    if "i_grpo_s200_plain" in done:
        pairs = [(o, n) for r in done["i_grpo_s200_plain"] for o, n, c in zip(r["type_old"], r["type"], r["correct"]) if c]
        agree = np.mean([o == n for o, n in pairs])
        moved = Counter((o, n) for o, n in pairs if o != n).most_common(5)
        L += ["## Sanity: plain GRPO, no hints, first 100 problems", "",
              f"{len(pairs)} correct answers; blind label = old label for {agree:.1%}. Most common changes: "
              + ", ".join(f"{o} → {n} ({k})" for (o, n), k in moved) + ".", ""]
    REPORT.write_text("\n".join(L) + "\n")


def run():
    while not judge_up(URL):
        log.info(f"waiting for the judge on {URL}")
        time.sleep(60)
    for s in FILES:
        if (OUT / f"{s}.typed.jsonl").exists():
            continue
        judge(s)
        report()
    log.info(f"all done, report in {REPORT}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%b %d %H:%M")
    import setproctitle
    setproctitle.setproctitle("Saatvik-rejudge-blind")
    {"run": run, "report": report}[sys.argv[1]]()
    if sys.argv[1] == "report" and REPORT.exists():
        print(REPORT.read_text())
