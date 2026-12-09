"""Hand-label check of the strategy judge on our own models' solutions (roadmap t06).

  sample  draw 60 correct Qwen solutions (30 base, 30 RL) from out/labels128, write the blind labeling page
          (out/handlabel/labeling_sheet.html: no model names, no judge labels) and the answer key
          (out/handlabel/key.jsonl, kept out of the page). Each of the three labelers labels all 60 in the page and
          sends back the CSV it exports.
  score   read the returned CSVs (out/handlabel/labels_*.csv) and compare humans with each other and with the judge.

  python src/measure/05_handlabel.py sample
  python src/measure/05_handlabel.py score"""
import argparse
import csv
import glob
import json
import random
from collections import Counter, defaultdict

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: common.py, judge.py
from common import ILL_POSED, OUT, PROC, ROOT, read_jsonl, write_jsonl
from judge import STRATEGY_DEFINITION

HL = OUT / "handlabel"
BASE = ["qwen2.5-14b-base", "qwen2.5-32b-base", "qwen2.5-7b-base", "qwen2.5-math-7b-base", "qwen2.5-math-1.5b-base"]
RL = ["qwen2.5-14b-simplerl", "qwen2.5-32b-simplerl", "qwen2.5-7b-simplerl", "qwen2.5-math-7b-simplerl",
      "qwen2.5-math-7b-oatzero", "qwen2.5-math-1.5b-oatzero"]
PER_MODEL = {**{m: 6 for m in BASE}, **{m: 5 for m in RL}}  # 30 base, 30 RL
MAX_PER_PROBLEM = 2
MAX_CHARS = 6000  # drops the 0.6% of correct solutions that ramble past this; a labeler can't read them fairly
REF_KEYS = ["strategy_id", "strategy_name", "method_summary", "key_steps", "equivalent_notes", "coding_scope_note"]


def sample(seed):
    rng = random.Random(seed)
    problems = {r["problem_id"]: r for r in read_jsonl(PROC / "problems.jsonl")}
    refs = defaultdict(list)
    for r in read_jsonl(PROC / "references.jsonl"):
        refs[r["problem_id"]].append({k: r[k] for k in REF_KEYS})
    pools = {}
    for m in PER_MODEL:
        gen = {(r["problem_id"], r["sample"]): r for r in read_jsonl(OUT / "generations128" / f"{m}.jsonl")}
        rows = [dict(r, response=gen[(r["problem_id"], r["sample"])]["response"])
                for r in read_jsonl(OUT / "labels128" / f"{m}.jsonl")]
        rows = [r for r in rows if r["problem_id"] not in ILL_POSED and r.get("label") and len(r["response"]) <= MAX_CHARS]
        rng.shuffle(rows)
        pools[m] = rows

    # round-robin over models so every model draws from the whole problem set, at most 2 picks per problem overall
    # and one per (model, problem)
    picked, per_problem, need = [], Counter(), dict(PER_MODEL)
    while any(need.values()):
        for m in PER_MODEL:
            if not need[m]:
                continue
            seen = {p["problem_id"] for p in picked if p["model"] == m}
            for i, r in enumerate(pools[m]):
                if per_problem[r["problem_id"]] < MAX_PER_PROBLEM and r["problem_id"] not in seen:
                    picked.append(pools[m].pop(i))
                    per_problem[r["problem_id"]] += 1
                    need[m] -= 1
                    break
            else:
                raise SystemExit(f"ran out of solutions for {m}")
    rng.shuffle(picked)

    items, key = [], []
    for n, r in enumerate(picked, 1):
        pid, iid = r["problem_id"], f"h{n:02d}"
        items.append({"id": iid, "problem_id": pid, "problem": problems[pid]["problem"], "answer": problems[pid]["gold"],
                      "solution": r["response"], "refs": refs[pid]})
        key.append({"id": iid, "problem_id": pid, "model": r["model"], "side": "base" if r["model"] in BASE else "rl",
                    "sample": r["sample"], "judge_label": r["label"], "judge_confidence": r.get("match_confidence"),
                    "judge_valid": r.get("judge_valid"), "condensed": r.get("condensed")})
    HL.mkdir(parents=True, exist_ok=True)
    write_jsonl(HL / "key.jsonl", key)

    data = json.dumps({"definition": STRATEGY_DEFINITION, "items": items}, ensure_ascii=False).replace("</", "<\\/")
    page = (ROOT / "src" / "handlabel_page.html").read_text().replace("/*DATA*/null", data)
    (HL / "page.html").write_text(page)  # what gets published as an artifact (the host adds the document skeleton)
    (HL / "labeling_sheet.html").write_text(
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
        "<style>[hidden]{display:none!important}body{margin:0}</style></head><body>\n" + page + "\n</body></html>\n")
    labels = Counter(k["judge_label"] == "novel" for k in key)
    print(f"{len(items)} items from {len(per_problem)} problems; judge said novel on {labels[True]}")
    print(f"wrote {HL / 'labeling_sheet.html'} (send this), {HL / 'page.html'}, {HL / 'key.jsonl'} (keep private)")


def cohen(a, b):
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def fleiss(rows):
    """rows: one list of labels per item, same number of raters each."""
    rows = [r for r in rows if len(r) >= 2]
    if not rows:
        return float("nan")
    k = len(rows[0])
    cats = sorted({x for r in rows for x in r})
    p_items = [(sum(c * c for c in Counter(r).values()) - k) / (k * (k - 1)) for r in rows]
    tot = Counter(x for r in rows for x in r)
    pe = sum((tot[c] / (len(rows) * k)) ** 2 for c in cats)
    pbar = sum(p_items) / len(rows)
    return (pbar - pe) / (1 - pe) if pe < 1 else 1.0


def score():
    key = {k["id"]: k for k in read_jsonl(HL / "key.jsonl")}
    human = defaultdict(dict)  # labeler -> item -> row
    for f in sorted(glob.glob(str(HL / "labels_*.csv"))):
        for r in csv.DictReader(open(f, newline="")):
            if r.get("label"):
                human[r["labeler"].strip() or f][r["item"]] = r
    names = sorted(human)
    if not names:
        raise SystemExit(f"no labels found: put the returned CSVs in {HL} as labels_<initials>.csv")
    print(f"labelers: {', '.join(f'{n} ({len(human[n])} items)' for n in names)}\n")

    def lab(n, i):
        return human[n][i]["label"]

    print("Cohen's kappa (items both labeled; 'uncertain' kept as its own label)")
    raters = names + ["judge"]
    get = {**{n: (lambda i, n=n: lab(n, i) if i in human[n] else None) for n in names},
           "judge": lambda i: key[i]["judge_label"]}
    for x in range(len(raters)):
        for y in range(x + 1, len(raters)):
            a, b = raters[x], raters[y]
            ids = [i for i in key if get[a](i) and get[b](i)]
            print(f"  {a:>8} vs {b:<8} {cohen([get[a](i) for i in ids], [get[b](i) for i in ids]):.3f}  (n={len(ids)})")
    full = [i for i in key if all(i in human[n] for n in names)]
    if len(names) >= 3:
        print(f"  Fleiss' kappa, humans only: {fleiss([[lab(n, i) for n in names] for i in full]):.3f} (n={len(full)})")
        print(f"  Fleiss' kappa, humans + judge: "
              f"{fleiss([[lab(n, i) for n in names] + [key[i]['judge_label']] for i in full]):.3f}")

    maj = {}
    for i in full:
        top, c = Counter(lab(n, i) for n in names).most_common(1)[0]
        if c > len(names) / 2 and top != "uncertain":
            maj[i] = top
    if maj:
        ids = list(maj)
        agree = sum(key[i]["judge_label"] == maj[i] for i in ids)
        print(f"\nJudge vs human majority: {agree}/{len(ids)} agree, kappa "
              f"{cohen([maj[i] for i in ids], [key[i]['judge_label'] for i in ids]):.3f}"
              f"  ({len(full) - len(ids)} items had no majority or majority 'uncertain')")
        for side in ("base", "rl"):
            s = [i for i in ids if key[i]["side"] == side]
            print(f"  {side:>4}: {sum(key[i]['judge_label'] == maj[i] for i in s)}/{len(s)} agree")
        hn = {i for i in ids if maj[i] == "novel"}
        jn = {i for i in ids if key[i]["judge_label"] == "novel"}
        print(f"  novel: humans {len(hn)}, judge {len(jn)}, both {len(hn & jn)}"
              f"  (judge catches {len(hn & jn)}/{len(hn)} human-novel; {len(jn - hn)} judge-novel the humans matched)")
        print("\nDisagreements (item, model, judge -> humans):")
        for i in ids:
            if key[i]["judge_label"] != maj[i]:
                print(f"  {i} {key[i]['problem_id']:<14} {key[i]['model']:<26} {key[i]['judge_label']:>7} -> "
                      f"{' '.join(lab(n, i) for n in names)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sample", "score"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sample(args.seed) if args.cmd == "sample" else score()
