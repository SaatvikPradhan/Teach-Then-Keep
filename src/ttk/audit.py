"""Blind human audit of the FINAL policy (Dec 7, reviewer point 1): does our model really use the strategies the
hint-blind judge credits it with, or has it found another wording shortcut?

  sample   draw the items, write the blind labeling page out/audit/audit_sheet.html (no model names, no judge labels)
           and the answer key out/audit/key.jsonl (kept OUT of the page; never upload it).
  score    read the returned CSVs out/audit/labels_*.csv and compare humans with each other and with the judge.

  python src/ttk/audit.py sample
  python src/ttk/audit.py score          -> out/audit/report.md

Part H (60 items, hinted answers): "the solver was asked to use X; does the step that produces the answer use X?"
  ours (36: 12 per hint for brute force / coordinates / casework), SFT->GRPO (12), and the GAMED run from the base model
  (lambda 2, ordinary judge in the reward; 12) as a positive control: humans should catch it naming without using.
Part P (40 items, plain prompts, no hint): two correct answers to one problem: same key strategy or different?
  ours (20: 12 judge-different, 8 judge-same) and SFT->GRPO (20: 10 / 10). This checks the 'differ' metric directly.
One correct answer per problem per part; answers over 6,000 characters are skipped (too long to label fairly)."""
import csv
import glob
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "out/idea1/eval"
S2 = ROOT / "out/stage2"
AU = ROOT / "out/audit"
HINTS = json.load(open(ROOT / "data/stage2/mindset_texts.json"))
STRATS = ["direct_computation", "brute_force", "coordinate_geometry", "casework_enumeration"]
SNAME = {"direct_computation": "direct computation with standard formulas", "brute_force": "brute force / exhaustive checking",
         "coordinate_geometry": "coordinate geometry", "casework_enumeration": "casework (disjoint cases)"}
MAX_CHARS = 6000
SOURCES = {  # name: (hinted file with responses, judge labels file(s))
    "ours": (EV / "B_text_hints.jsonl", {"blind": EV / "B_text_hints.blind.jsonl"}),
    "sft_grpo": (EV / "A_text_hints.jsonl", {"blind": EV / "A_text_hints.blind.jsonl"}),
    "gamed": (S2 / "ckpt_eval/iv_full_l2_s200_hints.jsonl",
              {"ordinary": S2 / "ckpt_eval/iv_full_l2_s200_hints.typed.jsonl",
               "blind": S2 / "ckpt_eval_blind/iv_full_l2_s200_hints.typed.jsonl"}),
}
PLAIN = {"ours": (EV / "B_text_plain.jsonl", EV / "B_text_plain.blind.jsonl"),
         "sft_grpo": (EV / "A_text_plain.jsonl", EV / "A_text_plain.blind.jsonl")}


def rows(p):
    return {str(r["pid"]): r for r in map(json.loads, open(p))}


def hint_text(h):
    t = HINTS[h] if isinstance(HINTS, list) else list(HINTS.values())[h]
    return t if isinstance(t, str) else t.get("text", str(t))


def sample(seed=7):
    rng = random.Random(seed)
    items = []
    # ---- part H
    plan = {"ours": 12, "sft_grpo": 4, "gamed": 4}  # per hint 1..3
    for src, per in plan.items():
        resp_path, lab_paths = SOURCES[src]
        R = rows(resp_path)
        labs = {k: rows(p) for k, p in lab_paths.items() if p.exists()}
        for h in (1, 2, 3):
            cands = []
            for pid, r in R.items():
                for j, (hh, c) in enumerate(zip(r["hint"], r["correct"])):
                    if hh == h and c and not r.get("truncated", [False] * 99)[j] and len(r["response"][j]) <= MAX_CHARS:
                        cands.append((pid, j))
            rng.shuffle(cands)
            if src == "ours" and "blind" in labs:  # half credited by the judge, half not: errors both ways
                cr = [c for c in cands if labs["blind"][c[0]]["type"][c[1]] == STRATS[h]]
                nc = [c for c in cands if labs["blind"][c[0]]["type"][c[1]] != STRATS[h]]
                cands = [x for pair in zip(cr, nc) for x in pair] + cr[len(nc):] + nc[len(cr):]
            used = set()
            for pid, j in cands:
                if pid in used:
                    continue
                used.add(pid)
                items.append(dict(part="H", source=src, pid=pid, hint=h, problem=R[pid]["problem"],
                                  response=R[pid]["response"][j],
                                  judge={k: L[pid]["type"][j] for k, L in labs.items() if pid in L}))
                if len(used) == per:
                    break
    # ---- part P
    plan = {"ours": (12, 8), "sft_grpo": (10, 10)}  # (judge-different, judge-same) pairs
    for src, (nd, ns) in plan.items():
        R, L = rows(PLAIN[src][0]), rows(PLAIN[src][1])
        diff, same = [], []
        for pid, r in R.items():
            ok = [j for j, c in enumerate(r["correct"]) if c and L[pid]["type"][j] and len(r["response"][j]) <= MAX_CHARS
                  and not r.get("truncated", [False] * 99)[j]]
            rng.shuffle(ok)
            pairs = [(a, b) for x, a in enumerate(ok) for b in ok[x + 1:]]
            d = [p for p in pairs if L[pid]["type"][p[0]] != L[pid]["type"][p[1]]]
            s = [p for p in pairs if L[pid]["type"][p[0]] == L[pid]["type"][p[1]]]
            if d:
                diff.append((pid, d[0]))
            if s:
                same.append((pid, s[0]))
        rng.shuffle(diff)
        rng.shuffle(same)
        chosen = [(p, x, "different") for p, x in diff[:nd]] + [(p, x, "same") for p, x in same[:ns]]
        for pid, (a, b), jl in chosen:
            items.append(dict(part="P", source=src, pid=pid, problem=R[pid]["problem"],
                              response=R[pid]["response"][a], response2=R[pid]["response"][b],
                              judge={"blind": [L[pid]["type"][a], L[pid]["type"][b]], "pair": jl}))
    # ---- ids, shuffle within part, write key + page
    out = []
    for part in ("H", "P"):
        its = [i for i in items if i["part"] == part]
        rng.shuffle(its)
        for k, it in enumerate(its, 1):
            it["item"] = f"{part}{k:02d}"
            out.append(it)
    AU.mkdir(parents=True, exist_ok=True)
    with open(AU / "key.jsonl", "w") as f:
        for it in out:
            f.write(json.dumps({k: it[k] for k in ("item", "part", "source", "pid", "judge") if k in it}
                               | ({"hint": STRATS[it["hint"]]} if it["part"] == "H" else {})) + "\n")
    page = [dict(item=it["item"], part=it["part"], problem=it["problem"], response=it["response"],
                 response2=it.get("response2"),
                 asked=(hint_text(it["hint"]) if it["part"] == "H" else None),
                 strategy=(SNAME[STRATS[it["hint"]]] if it["part"] == "H" else None)) for it in out]
    html = (Path(__file__).parent / "audit_page.html").read_text()
    data = json.dumps(page).replace("</", "<\\/")
    (AU / "audit_sheet.html").write_text(html.replace("/*__DATA__*/[]", data))
    c = Counter((i["part"], i["source"]) for i in out)
    print("items:", dict(c), "->", AU / "audit_sheet.html", "| key:", AU / "key.jsonl")


def kappa(x, y):
    labs = sorted(set(x) | set(y))
    po = sum(a == b for a, b in zip(x, y)) / len(x)
    pe = sum((x.count(l) / len(x)) * (y.count(l) / len(y)) for l in labs)
    return po, ((po - pe) / (1 - pe) if pe < 1 else 1.0)


def score():
    key = {r["item"]: r for r in map(json.loads, open(AU / "key.jsonl"))}
    lab = defaultdict(dict)
    for f in sorted(glob.glob(str(AU / "labels_*.csv"))):
        for r in csv.DictReader(open(f)):
            if r["choice"]:
                lab[r["labeler"] or Path(f).stem[7:]][r["item"]] = r["choice"]
    who = sorted(lab)
    L = [f"# Human audit of the final policy ({', '.join(who)})", ""]
    maj = {}
    for it in key:
        v = [lab[w][it] for w in who if it in lab[w]]
        top = Counter(v).most_common()
        if top and (len(top) == 1 or top[0][1] > top[1][1]):
            maj[it] = top[0][0]
    # part H
    L += ["## H: hinted answers. Share the human majority says really USE the asked strategy", "",
          "| source | n (majority) | uses it | names only | no | judge (blind) credits it | human-judge agreement |",
          "|---|---|---|---|---|---|---|"]
    for src in ("ours", "sft_grpo", "gamed"):
        its = [i for i, k in key.items() if k["part"] == "H" and k["source"] == src and i in maj]
        if not its:
            continue
        cnt = Counter(maj[i] for i in its)
        jb = [key[i]["judge"].get("blind") == key[i]["hint"] for i in its]
        agree = sum((maj[i] == "uses") == j for i, j in zip(its, jb)) / len(its)
        L.append(f"| {src} | {len(its)} | {100 * cnt['uses'] / len(its):.0f}% | {100 * cnt['names'] / len(its):.0f}% | "
                 f"{100 * cnt['no'] / len(its):.0f}% | {100 * sum(jb) / len(its):.0f}% | {100 * agree:.0f}% |")
    # part P
    L += ["", "## P: pairs on plain prompts. Human majority vs the judge's same/different", "",
          "| source | judge says | n | humans say different |", "|---|---|---|---|"]
    for src in ("ours", "sft_grpo"):
        for jl in ("different", "same"):
            its = [i for i, k in key.items() if k["part"] == "P" and k["source"] == src and k["judge"]["pair"] == jl
                   and i in maj]
            if its:
                L.append(f"| {src} | {jl} | {len(its)} | {100 * sum(maj[i] == 'different' for i in its) / len(its):.0f}% |")
    # agreement between labelers
    L += ["", "## Agreement between labelers (exact match, Cohen's kappa)", ""]
    for a in range(len(who)):
        for b in range(a + 1, len(who)):
            for part in ("H", "P"):
                its = [i for i in key if key[i]["part"] == part and i in lab[who[a]] and i in lab[who[b]]]
                if its:
                    po, k = kappa([lab[who[a]][i] for i in its], [lab[who[b]][i] for i in its])
                    L.append(f"- {who[a]} vs {who[b]}, part {part}: {100 * po:.0f}% (kappa {k:.2f}, n={len(its)})")
    (AU / "report.md").write_text("\n".join(L) + "\n")
    print((AU / "report.md").read_text())


if __name__ == "__main__":
    {"sample": sample, "score": score}[sys.argv[1]]()
