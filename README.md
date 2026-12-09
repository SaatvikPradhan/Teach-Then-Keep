# Teach, Then Keep: Preserving Solution Strategies Through RL

Code for our CSE 587 project (Hieu N. Nguyen, Saatvik Pradhan, Seungkyu Lee).

RL with verifiable rewards (RLVR) raises pass@1 on math, but it narrows *how* a model solves problems: RL models use
fewer distinct solution strategies per problem than their base models. This repository
1. **measures** strategy diversity with an LLM judge validated against human labels, and shows that RL narrows it
   across six Qwen base/RL pairs (1.5B–32B); and
2. proposes **Teach, Then Keep (TTK)**:
   - **Teach:** fine-tune the policy on solutions that a larger model wrote under strategy hints, keeping only solutions
     whose strategy the judge confirms.
   - **Keep:** run RL under the same hints with a novelty reward,
     $r(a) = c(a)\,(1 + \lambda\,\nu(a))$. The strategy labels come from a *hint-blind* judge, which masks the hint's
     words, so repeating the hint earns nothing.

Starting from the same fine-tuned model on MATH-500 prompts without hints, plain GRPO cuts diversity from 0.321 to
0.055, while TTK keeps 0.269 at a cost of 3.4 accuracy points.

## Repository layout

```
src/
  common.py, judge.py   shared paths/helpers and the strategy judge (prompts, hint-blind masking, type parsing)
  measure/              strategy judge, the 21 strategy types, base-vs-RL narrowing (paper §3)
  ttk/                  Teach, Then Keep: data generation, filtering, SFT, evaluation (§4-5)
  mindset/              RL trainer on Oat (Dr. GRPO + hints + novelty reward), checkpoint eval, pass@k,
                        the earlier hint-only runs and the gaming checks (§5-6)
  baselines/            weight interpolation, KL to the SFT model, unlikeliness reward (§5)
  stage1/               prefix-token fine-tuning pilot ("why teach first", §6)
  phase1/               forced-opening steerability check (§6)
  plots/                paper figures
scripts/                shell entry points, one folder per src/ folder
prompts/                Beyond Accuracy strategy-coding prompt + 4-shot examples (MIT, from the benchmark repo)
data/types/types.json   the 21 strategy types (name, definition, signs)
data/stage2/mindset_texts.json   the four hint texts
```

Outputs go to `out/` (not tracked). Some output folders keep their original names: `out/idea1/` = TTK,
`out/stage2/` = mindset runs, `out/keepdiv/` = baselines.

## Setup

Two conda environments:

| env | used for | key packages |
|---|---|---|
| `cbd` | judge, generation, SFT, evaluation, figures | Python 3.11, torch 2.13, vLLM 0.29, transformers 5.17, math-verify 0.9 |
| `oat` | RL training (Oat) | Python 3.10, torch 2.6, vLLM 0.8.4, transformers 4.51, oat-llm 0.1.3 |

RL builds on [understand-r1-zero](https://github.com/sail-sg/understand-r1-zero) (Oat-Zero recipe). Clone it and put it on
`PYTHONPATH` together with `src/`:

```bash
export PYTHONPATH=/path/to/understand-r1-zero:/path/to/Multitudes/src
```

Models (from Hugging Face): `Qwen/Qwen2.5-Math-1.5B` (policy), `Qwen/Qwen3.5-27B` (judge and solution writer). The
base/RL pairs for §3 are listed in `scripts/measure/generate.sh` and `scripts/measure/zoo.sh`.

Data:
- **Beyond Accuracy** (Yang et al. 2026): 80 AMC/AIME problems with reference strategies, used to build and validate
  the judge.
  ```bash
  pip install kagglehub openpyxl
  python -c "import kagglehub,shutil; p=kagglehub.dataset_download('mathstrategies/math-strategy-diversity-evaluation-framework'); shutil.copytree(p,'data/beyond_accuracy',dirs_exist_ok=True)"
  ```
- **MATH** levels 3–5 for training (`data/stage1/math_train.jsonl`, 5,586 problems) and **MATH-500** for evaluation.
  The training problems and MATH-500 share no problem (exact text match).

> The scripts were run on one 8-GPU server and use absolute paths (`/data/szp6118/...`) for the repo, conda
> environments, `HF_HOME` and model folders. Change these at the top of each script before running elsewhere.

## Reproducing the paper

### §3 Measuring strategies and RL narrowing (`src/measure`, `scripts/measure`)

| step | command | output |
|---|---|---|
| Prepare the benchmark | `python src/measure/00_prepare.py` | `data/processed/` |
| Judge vs. human coders | `scripts/measure/judge_check.sh` | `out/judge_check/` |
| Group 269 reference strategies into 21 types | `python src/measure/06_types.py propose && python src/measure/06_types.py assign` | `data/types/types.json` |
| Base vs. RL samples (32 or 128 per problem) | `scripts/measure/generate.sh`, `scripts/measure/s128.sh`, `scripts/measure/zoo.sh` | `out/generations*/` |
| Label strategies, compute diversity | `python src/measure/03_label.py`, `python src/measure/07_type_judge.py`, `python src/measure/04_metrics.py` | `out/labels*/`, `out/metrics*/` |
| Hand-label check | `python src/measure/05_handlabel.py` (page: `src/measure/handlabel_page.html`) | `out/handlabel/` |
| Release labeled answers | `python src/measure/hf_export.py` | `out/hf_upload/` |

### §4–5 Teach, Then Keep (`src/ttk`, `scripts/ttk`)

| step | command | GPUs | time |
|---|---|---|---|
| 1. Qwen3.5-27B writes 2 solutions per (problem, strategy hint) | `GPUS=0,1 scripts/ttk/gen.sh` | 2 | ~10 h |
| 2. Grade + hint-blind judge; keep confirmed solutions | `GPU=0 scripts/ttk/filter.sh` | 1 | ~3 h |
| 3. Build the SFT set and fine-tune the 1.5B | `GPUS=0,1 scripts/ttk/sft.sh` | 2 | ~1.5 h |
| 4. RL. `RUN=A`: SFT→GRPO; `RUN=B`: TTK (hints + novelty λ=2, hint-blind judge) | `RUN=B GPUS=0 JUDGE_GPU=1 scripts/ttk/rl.sh` | 2-3 | A ~13 h, B ~30 h |
| 5. Evaluate on MATH-500 (accuracy, differ, cross−same, adherence) | `GEN_GPU=0 JUDGE_GPU=1 MODELS=A,B scripts/ttk/eval.sh` | 2 | ~2-3 h |
| pass@k up to 256 | `scripts/ttk/passk.sh`, `scripts/ttk/passk256.sh` | 1+ | ~5 h |
| Second seed; ablations N (novelty, no hints) and C (hints, no novelty) | `scripts/ttk/seed2.sh`, `scripts/ttk/ablations.sh` | 3 | ~2 days |
| SFT on four-strategy problems only (data check) | `scripts/ttk/sft4h.sh` | 3 | ~4 h |

The RL trainer is `src/mindset/train_mindset.py`, launched through `src/mindset/run_oat.py` (a thin Oat wrapper).
Results land in `out/idea1/eval.md`.

### §5 Baselines (`src/baselines`, `scripts/baselines`)

`RUN=E1 GPU=0 scripts/baselines/rl.sh` trains from the TTK SFT model on one GPU: `E1` = GRPO + KL to the SFT model,
`E2` = unlikeliness reward (`src/baselines/train_unlikely.py`). Weight interpolation between SFT and SFT→GRPO:
`python src/baselines/mix.py`. Evaluation: `python src/baselines/evaluate.py run --models A,mix25,mix50,mix75 --gpu 0` (needs a judge server, `scripts/measure/judge_server.sh`).

### §6 Analysis

| question | code |
|---|---|
| Why teach first? Hints and novelty without SFT | `scripts/mindset/` (`main.sh`, `runs.sh`, `extra.sh`, `blind.sh`), `scripts/stage1/`, `scripts/phase1/` |
| Is the reward gamed through wording? | `scripts/mindset/rejudge_blind.sh` (hint-blind re-judge), `scripts/mindset/code_strategy.sh` (strategies read from Python programs) |
| Second judge family (Gemma) | `python src/ttk/judge2.py label && python src/ttk/judge2.py report` |
| Checkpoint curves and pass@k for the mindset runs | `scripts/mindset/ckpt_eval.sh`, `scripts/mindset/passk.sh` |

### Figures

```bash
python src/plots/figures.py         # §3 figures
python src/plots/figures_idea1.py   # TTK results, trade-off curve, pass@k
python src/plots/fig_pipeline.py    # method overview (Figure 2)
```

## Acknowledgements

The strategy-coding prompt and examples in `prompts/` come from the Beyond Accuracy benchmark
([math-strategy-diversity-eval](https://github.com/Emily2021Yang/math-strategy-diversity-eval), MIT). RL uses
[Oat](https://github.com/sail-sg/oat) and the Oat-Zero recipe from
[understand-r1-zero](https://github.com/sail-sg/understand-r1-zero).
