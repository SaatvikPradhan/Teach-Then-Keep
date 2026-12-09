"""Idea 2, measure only (Dec 2): read the strategy from a program instead of from an LLM judge.

The λ 2 run was paid for repeating its hint's wording without changing its method (out/stage2/hint_check.md). A
program can't do that: it has to run and print the right answer, so claiming a method earns nothing. Here the
step-200 models (and the base model) solve MATH-500 by writing Python; we run each program and label the correct ones
from the program's own structure (AST rules, no LLM):
  simulation      uses random inside a loop
  coordinate      points/coordinates: sympy.geometry, math.dist/hypot, sqrt of squared differences, coordinate names
  brute_force     searches: a loop or comprehension with a condition, or itertools product/permutations/combinations
  casework        separate cases: names like case1/case_2, or an if/elif chain with 3+ branches outside loops
  iteration       a loop without a condition (accumulating a series or a recurrence)
  symbolic        sympy solving or manipulation (solve, simplify, expand, factor, ...)
  direct          none of the above: straight arithmetic with formulas
plus a finer "signature" (which structural features the program has) as a second, label-free diversity measure.

  python src/mindset/code_strategy.py queue --gpus 1,4         # generate, run, label, report (scripts/mindset/code_strategy.sh)
  python src/mindset/code_strategy.py gen --model M --mode plain --out F [--limit N]   # one model, one GPU
  python src/mindset/code_strategy.py run F                     # execute + label one generation file
  python src/mindset/code_strategy.py report                    # out/stage2/code_strategy.md
Outputs: out/stage2/code_strategy/<stem>.jsonl (generations), <stem>.coded.jsonl (labels)."""
import argparse
import ast
import concurrent.futures as cf
import json
import logging
import os
import re
import resource
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ckpt_eval import BASE, EVAL_DATA, S2, TEXTS, boot_ci, checkpoint  # noqa: E402

OUT = S2 / "code_strategy"
REPORT = S2 / "code_strategy.md"
PY = "/data/szp6118/conda-envs/oat/bin/python"  # has sympy and numpy; runs the generated programs
CODE_ASK = ("Write a Python program that solves this problem. Answer with only the program, in one ```python code "
            "block. The program must compute the answer itself, not print an answer worked out by hand, and print only "
            "the final answer.")
PREFILL = "```python\n"  # the answer starts inside the code block, so the method has to be in the code
HEAD = ("<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n"
        "<|im_start|>user\n")
TAIL = "<|im_end|>\n<|im_start|>assistant\n"
TASKS = [("base", 0, "plain"), ("i_grpo", 200, "plain"), ("iv_full_l2", 200, "plain"), ("iv_full", 200, "plain"),
         ("iv_full_l2_blind", 200, "plain"), ("i_grpo", 200, "hints"), ("iv_full_l2", 200, "hints"),
         ("iv_full_l2_blind", 200, "hints"), ("base", 0, "hints")]
NAMES = {"base": "base model", "i_grpo": "GRPO", "iv_full": "full, λ 0.5", "iv_full_l2": "full, λ 2",
         "iv_full_l2_blind": "full, λ 2, blind-judge reward"}
HINT_CLASS = {0: "direct", 1: "brute_force", 2: "coordinate", 3: "casework"}
CLASSES = ["direct", "symbolic", "brute_force", "iteration", "casework", "coordinate", "simulation", "hardcoded"]
BLOCKED = re.compile(r"\b(import\s+(os|subprocess|shutil|socket|requests|urllib|pathlib|ctypes|multiprocessing)\b|"
                     r"from\s+(os|subprocess|shutil|socket|requests|urllib|pathlib|ctypes|multiprocessing)\b|"
                     r"__import__|\bopen\s*\(|\beval\s*\(|\bexec\s*\(|\bcompile\s*\()")
log = logging.getLogger("code_strategy")


def prompt(problem, hint=None):
    return HEAD + problem + ("\n" + hint if hint else "") + "\n" + CODE_ASK + TAIL + PREFILL


def stem(run, step, mode):
    return f"{run}_s{step:03d}_{mode}"


# ---------------------------------------------------------------- generation (subprocess, one model, one GPU)
def gen(a):
    import setproctitle
    setproctitle.setproctitle(f"Saatvik-codestrat-{Path(a.out).stem}")
    from datasets import load_from_disk
    from vllm import LLM, SamplingParams
    ds = load_from_disk(EVAL_DATA)["math"]
    rows = [{"pid": i, "problem": x["problem"], "answer": x["answer"]} for i, x in enumerate(ds)][: a.limit or None]
    texts = json.loads(TEXTS.read_text())
    if a.mode == "plain":
        prompts, hints, n = [prompt(r["problem"]) for r in rows], [-1], 16
    else:
        prompts, hints, n = [prompt(r["problem"], t) for r in rows for t in texts], list(range(len(texts))), 4
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=4096, seed=a.seed,
              enforce_eager=True, enable_prefix_caching=True, max_num_seqs=512)
    outs = llm.generate(prompts, SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=3000))
    per = len(hints)
    for i, r in enumerate(rows):
        r["hint"], r["response"], r["truncated"] = [], [], []
        for h in range(per):
            for c in outs[i * per + h].outputs:
                r["hint"].append(hints[h])
                r["response"].append(PREFILL + c.text)
                r["truncated"].append(c.finish_reason == "length")
    with open(a.out + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"[code_strategy] generated {a.out}: {len(rows)} problems", flush=True)


# ---------------------------------------------------------------- execution (sandboxed subprocess)
def extract_code(text):
    """The first ```python block (the prefilled one); an unclosed block runs to the end."""
    m = re.search(r"```python\s*\n(.*?)(?:```|$)", text, re.S)
    return (m.group(1).strip() or None) if m else None


TRIVIAL_CALLS = {"print", "symbols", "Symbol", "Rational", "sqrt", "float", "int", "str"}


def n_ops(code):
    """Computation steps: arithmetic, loops, comprehensions, calls other than print/symbols/casts. Under 3 means the
    program just prints an answer worked out by hand."""
    t = ast.parse(code)
    calls = [n for n in ast.walk(t) if isinstance(n, ast.Call) and not (
        isinstance(n.func, ast.Name) and n.func.id in TRIVIAL_CALLS)]
    return len(calls) + sum(isinstance(n, (ast.BinOp, ast.For, ast.While, ast.ListComp, ast.GeneratorExp))
                            for n in ast.walk(t))


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
    os.setsid()


def execute(code):
    """(status, printed last line). status: ok, error, timeout, blocked."""
    if BLOCKED.search(code):
        return "blocked", None
    with tempfile.TemporaryDirectory(prefix="saatvik-code-") as d:
        p = Path(d) / "prog.py"
        p.write_text(code)
        try:
            r = subprocess.run([PY, "-I", str(p)], cwd=d, capture_output=True, text=True, timeout=15,
                               preexec_fn=limits, env={"PATH": "/usr/bin:/bin", "HOME": d, "OMP_NUM_THREADS": "1",
                                                       "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        except subprocess.TimeoutExpired:
            return "timeout", None
    lines = [l.strip() for l in r.stdout.splitlines() if l.strip()]
    if r.returncode != 0 or not lines:
        return "error", None
    return "ok", lines[-1][:300]


def candidates(out):
    """Ways to read the printed answer: as is, after 'is'/':'/'=', and without trailing '.0'."""
    c = [out]
    m = re.split(r"(?:\bis\b|:|=)\s*", out)
    if len(m) > 1:
        c.append(m[-1].strip().rstrip("."))
    c += [re.sub(r"(?<=\d)\.0+$", "", x) for x in list(c)]
    return list(dict.fromkeys(x for x in c if x))


def grade(out, ref):
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    from understand_r1_zero.math_grader import boxed_reward_fn
    gold = parse("$" + ref + "$", extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
    for c in candidates(out):
        try:
            if boxed_reward_fn("\\boxed{" + c + "}", ref, fast=True)[1] > 0:
                return True
        except Exception:
            pass
        try:
            if gold and verify(gold, parse(c, extraction_config=[ExprExtractionConfig(), LatexExtractionConfig()])):
                return True
        except Exception:
            pass
    return False


# ---------------------------------------------------------------- strategy from the program
SYMBOLIC = {"solve", "solveset", "nsolve", "linsolve", "simplify", "expand", "factor", "together", "apart", "diff",
            "integrate", "limit", "summation", "series", "roots", "Poly", "Eq", "symbols", "Symbol", "Matrix",
            "nsimplify", "rsolve", "trigsimp", "cancel", "collect"}
GEOMETRY = {"Point", "Point2D", "Line", "Segment", "Circle", "Triangle", "Polygon", "Ray", "Ellipse"}
ITERTOOLS = {"product", "permutations", "combinations", "combinations_with_replacement"}
COORD_WORDS = re.compile(r"^(dist|distance|slope|midpoint|shoelace)", re.I)
XY = re.compile(r"^(?:([xy])_?([0-9a-z])|([A-Z])_?([xy]))$")  # x1/y1, xA/yA, Ax/Ay (needs both an x and a y)


def features(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    f = dict(loop=False, cond_loop=False, itertools=False, comp_filter=False, symbolic=False, geometry=False,
             coord=False, random=False, chain3=False, case_names=False, func=False, recursion=False)
    funcs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    f["func"] = bool(funcs)
    in_loop, xy, points = set(), {}, 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While)):
            f["loop"] = True
            for sub in ast.walk(node):
                in_loop.add(id(sub))
                if sub is not node and isinstance(sub, (ast.If, ast.Compare)) and not (
                        isinstance(node, ast.While) and sub is node.test):
                    f["cond_loop"] = True
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            if any(g.ifs for g in node.generators):
                f["comp_filter"] = True
            if any(isinstance(s, ast.Compare) for s in ast.walk(node.elt if hasattr(node, "elt") else node.key)):
                f["comp_filter"] = True
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) else [])
            if any(m and m.startswith("random") for m in mods):
                f["random"] = True
            if any(m and "geometry" in m for m in mods):
                f["geometry"] = True
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
            if name in ITERTOOLS:
                f["itertools"] = True
            if name in SYMBOLIC:
                f["symbolic"] = True
            if name in GEOMETRY:
                f["geometry"] = True
            if name in ("dist", "hypot"):
                f["coord"] = True
            if name in funcs and any(isinstance(p, ast.FunctionDef) and p.name == name and
                                     any(s is node for s in ast.walk(p)) for p in ast.walk(tree)):
                f["recursion"] = True
            if name == "sqrt" and node.args and _squared_diffs(node.args[0]):
                f["coord"] = True
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if COORD_WORDS.search(node.id):
                f["coord"] = True
            m = XY.match(node.id)
            if m:
                axis, key = (m[1], m[2]) if m[1] else (m[4], m[3])
                xy.setdefault(key, set()).add(axis)
            if re.match(r"^case_?\d", node.id, re.I):
                f["case_names"] = True
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Tuple) and len(node.value.elts) == 2 and \
                all(isinstance(e, (ast.Constant, ast.UnaryOp, ast.BinOp, ast.Name)) for e in node.value.elts) and \
                any(isinstance(t, ast.Name) and re.match(r"^[A-Z]\d?$", t.id) for t in node.targets):
            points += 1
        elif isinstance(node, ast.If) and id(node) not in in_loop:
            k, cur = 1, node
            while len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                k, cur = k + 1, cur.orelse[0]
            if k + bool(cur.orelse) >= 3:
                f["chain3"] = True
    if any(v == {"x", "y"} for v in xy.values()) or points >= 2:
        f["coord"] = True
    return f


def _squared_diffs(expr):
    """sqrt((a - b)**2 + (c - d)**2): a sum of squared differences, as in a distance formula."""
    sq = [n for n in ast.walk(expr) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow)
          and isinstance(n.right, ast.Constant) and n.right.value == 2 and isinstance(n.left, ast.BinOp)
          and isinstance(n.left.op, ast.Sub)]
    return len(sq) >= 2


def classify(f):
    if f is None:
        return None
    if f["random"] and f["loop"]:
        return "simulation"
    if f["geometry"] or f["coord"]:
        return "coordinate"
    if f["itertools"] or f["cond_loop"] or f["comp_filter"]:
        return "brute_force"
    if f["case_names"] or f["chain3"]:
        return "casework"
    if f["loop"] or f["recursion"]:
        return "iteration"
    if f["symbolic"]:
        return "symbolic"
    return "direct"


def signature(f):
    return None if f is None else "".join("1" if f[k] else "0" for k in sorted(f))


def run_file(path, threads=48):
    rows = [json.loads(l) for l in open(path)]
    jobs = [(i, j, extract_code(resp)) for i, r in enumerate(rows) for j, resp in enumerate(r["response"])]
    for r in rows:
        n = len(r["response"])
        r.update(code=[None] * n, status=[None] * n, printed=[None] * n, correct=[False] * n, strategy=[None] * n,
                 signature=[None] * n)

    def one(job):
        i, j, code = job
        if code is None:
            return i, j, None, "no_code", None
        status, out = execute(code)
        return i, j, code, status, out

    st = time.time()
    with cf.ThreadPoolExecutor(threads) as pool:
        for i, j, code, status, out in pool.map(one, jobs):
            r = rows[i]
            r["code"][j], r["status"][j], r["printed"][j] = code, status, out
            if status == "ok" and not r["truncated"][j] and grade(out, r["answer"]):
                f = features(code)
                r["correct"][j] = True
                if f is not None and n_ops(code) < 3:
                    r["strategy"][j] = "hardcoded"  # counts for accuracy, left out of diversity
                else:
                    r["strategy"][j], r["signature"][j] = classify(f), signature(f)
    out = Path(str(path).replace(".jsonl", ".coded.jsonl"))
    with open(str(out) + ".tmp", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    os.replace(str(out) + ".tmp", out)
    n = sum(len(r["status"]) for r in rows)
    log.info(f"ran {path.name}: {n} answers in {time.time() - st:.0f}s, code {_share(rows, lambda s: s != 'no_code')}, "
             f"runs {_share(rows, lambda s: s == 'ok')}, correct {np.mean([c for r in rows for c in r['correct']]):.1%}")
    return out


def _share(rows, cond):
    xs = [cond(s) for r in rows for s in r["status"]]
    return f"{np.mean(xs):.1%}"


# ---------------------------------------------------------------- report
def pairs(labels):
    """(pairs, differing pairs) among a list of labels."""
    n = len(labels)
    same = sum(c * (c - 1) // 2 for c in np.unique(labels, return_counts=True)[1]) if n else 0
    return n * (n - 1) // 2, n * (n - 1) // 2 - same


def per_problem(rows, key):
    """Per problem: [pairs, differ, cross pairs, cross differ, same-hint pairs, same-hint differ, distinct labels]."""
    out = []
    for r in rows:
        lab = [(h, s) for h, c, s, t in zip(r["hint"], r["correct"], r[key], r["strategy"])
               if c and s and t != "hardcoded"]
        p, d = pairs([s for _, s in lab])
        sp = sd = 0
        for h in set(h for h, _ in lab):
            a, b = pairs([s for hh, s in lab if hh == h])
            sp, sd = sp + a, sd + b
        out.append([p, d, p - sp, d - sd, sp, sd, len(set(s for _, s in lab))])
    return np.array(out, dtype=float)


def report():
    done = {stem(*t): [json.loads(l) for l in open(OUT / f"{stem(*t)}.coded.jsonl")]
            for t in TASKS if (OUT / f"{stem(*t)}.coded.jsonl").exists()}
    if not done:
        return
    for v in done.values():
        v.sort(key=lambda r: r["pid"])
    fd = lambda a, idx: a[idx, 1].sum() / max(a[idx, 0].sum(), 1)
    cms = lambda a, idx: a[idx, 3].sum() / max(a[idx, 2].sum(), 1) - a[idx, 5].sum() / max(a[idx, 4].sum(), 1)
    L = ["# Idea 2, measure only: strategy read from the program (Dec 2)", "",
         "MATH-500, the model solves by writing Python (src/mindset/code_strategy.py). A program counts as correct only "
         "if it runs and prints the right answer; its strategy comes from AST rules, not an LLM, so claiming a method "
         "earns nothing. differ = share of pairs of correct programs to the same problem whose labels differ; "
         "signature = the same with the finer structural signature. Programs that only print a hand-worked answer "
         "(under 3 computation steps) count for accuracy but are left out of diversity (hardcoded column). "
         "vs GRPO: 95% paired bootstrap CI over problems.", ""]
    for mode in ("plain", "hints"):
        stems = [stem(*t) for t in TASKS if t[2] == mode and stem(*t) in done]
        if not stems:
            continue
        ref = stem("i_grpo", 200, mode)
        L += [f"## {mode}", "", "| model | wrote code | runs | correct | labels per problem | differ | differ vs GRPO "
              "[95% CI] | signature differ | signature vs GRPO [95% CI] |" + (" cross - same [95% CI] |" if mode == "hints" else ""),
              "|---|---|---|---|---|---|---|---|---|" + ("---|" if mode == "hints" else "")]
        for s in stems:
            rows = done[s]
            st = [x for r in rows for x in r["status"]]
            acc = np.mean([c for r in rows for c in r["correct"]])
            cells = []
            for key in ("strategy", "signature"):
                a = per_problem(rows, key)
                n, allx = len(a), np.arange(len(a))
                vs = "-"
                if s != ref and ref in done and len(done[ref]) == n:
                    b = per_problem(done[ref], key)
                    lo, hi = boot_ci(lambda idx: fd(a, idx) - fd(b, idx), n)
                    vs = f"{fd(a, allx) - fd(b, allx):+.3f} [{lo:+.3f}, {hi:+.3f}]"
                cells.append((a, fd(a, allx), vs))
            a = cells[0][0]
            has = a[:, 6] > 0
            line = (f"| {NAMES[s.split('_s')[0]]} | {np.mean([x != 'no_code' for x in st]):.0%} | "
                    f"{np.mean([x == 'ok' for x in st]):.0%} | {acc:.1%} | {a[has, 6].mean():.2f} | {cells[0][1]:.3f} | "
                    f"{cells[0][2]} | {cells[1][1]:.3f} | {cells[1][2]} |")
            if mode == "hints":
                lo, hi = boot_ci(lambda idx: cms(a, idx), len(a))
                line += f" {cms(a, np.arange(len(a))):+.3f} [{lo:+.3f}, {hi:+.3f}] |"
            L.append(line)
        L += ["", "Share of correct programs by label:", "", "| model | " + " | ".join(CLASSES) + " |",
              "|---|" + "---|" * len(CLASSES)]
        for s in stems:
            xs = [x for r in done[s] for c, x in zip(r["correct"], r["strategy"]) if c]
            L.append(f"| {NAMES[s.split('_s')[0]]} | " + " | ".join(f"{xs.count(c) / max(len(xs), 1):.0%}" for c in CLASSES) + " |")
        if mode == "hints":
            L += ["", "Share of correct programs whose label matches the hint:", "",
                  "| model | hint 0 → direct | hint 1 → brute force | hint 2 → coordinate | hint 3 → casework |",
                  "|---|---|---|---|---|"]
            for s in stems:
                cells = []
                for h, cl in HINT_CLASS.items():
                    xs = [x for r in done[s] for hh, c, x in zip(r["hint"], r["correct"], r["strategy"]) if hh == h and c]
                    cells.append(f"{xs.count(cl) / max(len(xs), 1):.0%} (n={len(xs)})")
                L.append(f"| {NAMES[s.split('_s')[0]]} | " + " | ".join(cells) + " |")
        L.append("")
    REPORT.write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- queue
def queue(a):
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [t for t in TASKS if not (OUT / f"{stem(*t)}.coded.jsonl").exists()]
    lock, runner = threading.Lock(), cf.ThreadPoolExecutor(4)  # labeling runs as child processes

    def run_and_report(path):
        # math_verify's parse uses signal.alarm, which only works in a main thread: grade in a child process
        try:
            if subprocess.run([sys.executable, __file__, "run", str(path)]).returncode != 0:
                log.error(f"running {path} failed")
        except Exception:
            log.exception(f"running {path} failed")

    def worker(gpu):
        while True:
            with lock:
                if not todo:
                    return
                t = todo.pop(0)
            s = stem(*t)
            g = OUT / f"{s}.jsonl"
            if not g.exists():
                path = BASE if t[0] == "base" else checkpoint(t[0], t[1])
                log.info(f"GPU {gpu}: generating {s} from {path}")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, VLLM_ENABLE_V1_MULTIPROCESSING="0",
                           VLLM_PROCESS_NAME_PREFIX="Saatvik")
                cmd = [sys.executable, __file__, "gen", "--model", path, "--mode", t[2], "--out", str(g)]
                if a.limit:
                    cmd += ["--limit", str(a.limit)]
                if subprocess.run(cmd, env=env).returncode != 0:
                    log.error(f"generation failed for {s}")
                    continue
            runner.submit(run_and_report, g)

    threads = [threading.Thread(target=worker, args=(g,)) for g in a.gpus.split(",")]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    runner.shutdown(wait=True)
    report()
    log.info(f"all done, report in {REPORT}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%b %d %H:%M")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "run", "report", "queue"])
    ap.add_argument("file", nargs="?")
    ap.add_argument("--model")
    ap.add_argument("--mode", default="plain")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpus", default="1,4")
    a = ap.parse_args()
    if a.cmd != "gen":
        import setproctitle
        setproctitle.setproctitle("Saatvik-codestrat")
    if a.cmd == "gen":
        gen(a)
    elif a.cmd == "run":
        run_file(Path(a.file))
        report()
    elif a.cmd == "report":
        report()
        print(REPORT.read_text())
    else:
        queue(a)
