"""Evaluate keep-diversity models with Saatvik's Idea 1 evaluation (src/ttk/eval_idea1.py), unchanged, so every number
is comparable with out/idea1/eval.md. Only the output folder, model names, process titles and judge thread count differ.

Models (--models, comma-separated):
  sft, A            Idea 1 SFT model and run A step 200 (SFT -> plain GRPO): the two ends of E0
  base, grpo        base model and Stage 2 plain GRPO step 200 (his files, reused)
  mix25/mix50/mix75 E0: weight mixes (src/baselines/mix.py)
  E1, E2 [@step]    our RL runs (scripts/baselines/rl.sh), default step 200
Answers already generated and labeled by Saatvik (out/idea1/eval/) are copied, not redone.
Report out/keepdiv/eval.md: his tables, plus plain-text differ / accuracy vs run A with 95% paired bootstrap CIs.
  JUDGE_URL=http://localhost:8424/v1 python src/baselines/evaluate.py run --models A,mix25,mix50,mix75 --gpu 3"""
import argparse
import glob
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SZ = Path("/data/szp6118/Multitudes")
sys.path.insert(0, str(SZ / "src/ttk"))
import eval_idea1 as E  # noqa: E402

E.EV = ROOT / "out/keepdiv/eval"
E.REPORT = ROOT / "out/keepdiv/eval.md"
OUT = ROOT / "out/keepdiv"
THREADS = int(os.environ.get("JUDGE_THREADS", "32"))  # his judge also serves his RL run: stay light
log = logging.getLogger("keepdiv_eval")
_orig_model_path, _orig_judge = E.model_path, E.judge_text


def model_path(name):
    if name.startswith("mix"):
        p = OUT / f"mix_a{name[3:]}"
        return str(p) if (p / "model.safetensors").exists() else None
    run, _, step = name.partition("@")
    if run in ("E1", "E2", "E1b"):
        step = int(step or 200)
        cands = [(f"rl_{run}", step)]  # resumed runs (scripts/baselines/rl.sh RESUME=k): step s is their step s - k
        for r in glob.glob(str(OUT / f"rl_{run}_from*")):
            if not os.path.isdir(r):  # skip rl_<run>_from<k>.log
                continue
            k = int(r.rsplit("_from", 1)[1])
            if step > k:
                cands.insert(0, (os.path.basename(r), step - k))
        for name, s in cands:
            for d in glob.glob(str(OUT / name / "debug_*" / "saved_models" / f"step_{s:05d}")):
                if os.path.exists(os.path.join(d, "model.safetensors")):
                    return d
        return None
    return _orig_model_path(name)


def generate(model, kind, mode, gpu):
    out = E.fname(model, kind, mode)
    if out.exists():
        return out
    src = E.REUSE.get((model, kind, mode))
    if src and src.exists():
        shutil.copy(src, out)
        return out
    path = model_path(model)
    if not path:
        raise FileNotFoundError(f"no checkpoint for {model}")
    script = SZ / ("src/mindset/ckpt_eval.py" if kind == "text" else "src/mindset/code_strategy.py")
    cmd = [E.OAT_PY, str(ROOT / "src/baselines/gen_wrap.py"), str(script), "gen", "--model", path, "--mode", mode,
           "--out", str(out)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), VLLM_ENABLE_V1_MULTIPROCESSING="0",
               VLLM_PROCESS_NAME_PREFIX="Seungkyu", HF_HOME="/data/sjl6932/hf_cache",
               PYTHONPATH="/data/szp6118/understand-r1-zero:" + str(SZ / "src"))
    log.info(f"generating {out.name} from {path} on GPU {gpu}")
    if subprocess.run(cmd, env=env, cwd="/data/szp6118/understand-r1-zero").returncode != 0:
        raise RuntimeError(f"generation failed: {out.name}")
    return out


E.model_path = model_path
E.generate = generate
E.judge_text = lambda path: _orig_judge(path, threads=THREADS)


def seed_from_his():
    """Copy his finished generations and labels for models we reuse (never regenerate what exists)."""
    E.EV.mkdir(parents=True, exist_ok=True)
    for f in (SZ / "out/idea1/eval").glob("*.jsonl"):
        if not (E.EV / f.name).exists():
            shutil.copy(f, E.EV / f.name)


def vs_a():
    """Plain text accuracy and differ, each model minus run A (paired bootstrap over problems)."""
    ids = {t["id"] for t in E.json.load(open(SZ / "data/types/types.json"))["types"]}
    get = lambda m: E.load(Path(str(E.fname(m, "text", "plain")).replace(".jsonl", ".blind.jsonl")))
    ref = get("A")
    if not ref:
        return ""
    ra = E.text_stats(ref, ids)[0]
    differ = lambda a, idx: a[idx, 3].sum() / max(a[idx, 2].sum(), 1)
    acc = lambda a, idx: a[idx, 0].sum() / a[idx, 1].sum()
    order = ["sft", "mix25", "mix50", "mix75", "A"]
    models = [m for m in order if E.fname(m, "text", "plain").exists()]
    models += sorted({f.name.rsplit("_", 2)[0] for f in E.EV.glob("E*_text_plain.blind.jsonl")})
    L = ["", "## vs run A (text, plain, hint-blind judge)", "",
         "| model | accuracy | vs A [95% CI] | differ | vs A [95% CI] |", "|---|---|---|---|---|"]
    for m in models:
        r = get(m)
        if not r:
            continue
        a = E.text_stats(r, ids)[0]
        n = np.arange(len(a))
        L.append(f"| {m} | {acc(a, n):.1%} | {E.ci_vs(a, ra, acc) if m != 'A' else '-'} | {differ(a, n):.3f} | "
                 f"{E.ci_vs(a, ra, differ) if m != 'A' else '-'} |")
    return "\n".join(L) + "\n"


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%b %d %H:%M")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--models", default="A,mix25,mix50,mix75")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--gen-only", action="store_true", help="generate + code labels, skip the judge (no judge up)")
    a = ap.parse_args()
    if a.gen_only:
        E.judge_text = lambda path: path
    import setproctitle
    setproctitle.setproctitle("Seungkyu-keepdiv-eval")
    seed_from_his()
    if a.cmd == "run":
        E.run(a)  # generates, labels, writes the report
    else:
        E.report()
    E.REPORT.write_text(E.REPORT.read_text().replace("# Idea 1: multi-strategy SFT, then RL",
                                                     "# Keep diversity through RL (E0-E2), Idea 1 evaluation") + vs_a())
    print(E.REPORT.read_text())


if __name__ == "__main__":
    main()
