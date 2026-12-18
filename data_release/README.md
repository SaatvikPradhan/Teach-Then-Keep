# Data

Everything here is built by `python src/release/make_release.py` from the local `data/` and `out/` folders. Files are
gzipped JSON lines (`zcat file.jsonl.gz | head -1`).

## `teach/`: training data

| file | records | what |
|---|---|---|
| `sft_4_strategies.jsonl.gz` | 15,976 | The **Teach** set. Qwen3.5-27B solutions to 4,987 MATH problems (levels 3-5), written under one of four strategy hints and kept only when correct and when a hint-blind judge confirms the strategy. Fields: `problem_id`, `strategy`, `hint` (index into `mindset_texts.json`; `-1` = no hint in the prompt), `prompt`, `response`. |
| `math_train_problems.jsonl.gz` | 5,586 | MATH levels 3-5 training problems used to write the Teach set. None appears in MATH-500. |

The RL step uses Oat-Zero's `math_lvl3to5_8k` problems from
[understand-r1-zero](https://github.com/sail-sg/understand-r1-zero) (`datasets/train/`).

The four strategies, in hint-index order 0-3, are `direct_computation`, `brute_force`, `coordinate_geometry` and
`casework_enumeration`; `mindset_texts.json` holds the hint text for each. `types.json` lists the 21 strategy types the judge chooses from.

## `math500/`: model answers with strategy labels

One file per model and prompt type; 500 records (one per MATH-500 problem) each.

- `<model>.plain.jsonl.gz`: 16 answers per problem without a hint (used for accuracy and strategy diversity).
- `<model>.hints.jsonl.gz`: 16 answers per problem, 4 under each of the 4 hints (`hint[j]` = index into
  `mindset_texts.json`; used for hint separation).

Fields: `pid`, `problem`, `answer` (reference), `responses` (list of 16), `truncated`, `correct` (graded with
Oat-Zero's boxed-answer grader), `type_qwen` (label from the hint-blind Qwen3.5-27B judge, `null` for wrong answers), and in plain files
`type_gpt` (label from `gpt-6-luna` with hint words and strategy names hidden; `null` where not labeled).

| file prefix | model in the paper | GPT labels |
|---|---|---|
| `base` | Qwen2.5-Math-1.5B | yes |
| `grpo_from_base` | GRPO from base | yes |
| `sft_teach` | SFT (after Teach) | yes |
| `sft_grpo_seed1`, `sft_grpo_seed2` | SFT → GRPO, two seeds | yes |
| `ours_keep` | **Ours (Teach, Then Keep)** | yes |
| `hints_only_seed1`, `hints_only_seed2` | Ablation: hints without the novelty reward | yes |
| `unlikeliness` | SFT → Unlikeliness reward | yes |
| `outcome_exploration` | SFT → Outcome-based exploration | yes |
| `grpo_kl` | SFT → GRPO + KL penalty | no |
| `interp_0.25`, `interp_0.50`, `interp_0.75` | Weight interpolation between SFT and SFT → GRPO | no |

Strategy diversity = the share of pairs of correct answers to the same problem whose labels differ, pooled over
problems (`src/ttk/eval_idea1.py`, `src/ttk/gpt_judge.py`).

MATH-500 problems come from [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) (MIT).
