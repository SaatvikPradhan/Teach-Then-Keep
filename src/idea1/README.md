# Idea 1: multi-strategy SFT, then RL with a blind-judge novelty reward

Run order. Each step waits for the one before. Logs and outputs go to `out/idea1/`.

| step | what | script | GPUs | time |
|---|---|---|---|---|
| 1 | Qwen3.5-27B writes solutions under 4 strategies | `scripts/idea1_gen.sh` | 2 | done Dec 3 |
| 2 | grade + hint-blind judge, keep confirmed ones | `scripts/idea1_filter.sh` | 1 | running Dec 3 |
| 3 | build SFT set + fine-tune 1.5B | `scripts/idea1_sft.sh` | 1–2 | ~2–4 h |
| 4 | tag check: go / no-go | `scripts/idea1_eval.sh` | 2 (gen + judge) | ~3–4 h |
| 5 | (optional) 2-step smoke test of run B on 1 GPU | `SMOKE=1 scripts/idea1_rl.sh` | 2 | ~30 min |
| 6 | RL run A: SFT → GRPO | `RUN=A scripts/idea1_rl.sh` | 2 | ~13 h |
| 7 | RL run B: SFT → hints + novelty (λ 2, blind judge) | `RUN=B scripts/idea1_rl.sh` | 1 train + 1 judge | ~35–40 h |
| 8 | final comparison | `MODELS=A,B scripts/idea1_eval.sh` | 2 | ~3 h |

Steps 6 and 7 each need 2 GPUs, so with only 2 GPUs they run one after the other.

Commands (change the GPU numbers as needed):

```bash
tmux new -d -s saatvik-idea1sft "env GPUS=3,4 /data/szp6118/Multitudes/scripts/idea1_sft.sh"
tmux new -d -s saatvik-idea1eval "env GEN_GPU=4 JUDGE_GPU=3 MODELS=base,grpo,sft /data/szp6118/Multitudes/scripts/idea1_eval.sh"
tmux new -d -s saatvik-idea1-smoke "env SMOKE=1 RUN=B GPUS=3 JUDGE_GPU=4 /data/szp6118/Multitudes/scripts/idea1_rl.sh"
tmux new -d -s saatvik-idea1-A "env RUN=A GPUS=3,4 /data/szp6118/Multitudes/scripts/idea1_rl.sh"
tmux new -d -s saatvik-idea1-B "env RUN=B GPUS=3 JUDGE_GPU=4 /data/szp6118/Multitudes/scripts/idea1_rl.sh"
tmux new -d -s saatvik-idea1eval2 "env GEN_GPU=4 JUDGE_GPU=3 MODELS=A,B /data/szp6118/Multitudes/scripts/idea1_eval.sh"
```

Go / no-go after step 4 (`out/idea1/eval.md`):
1. under the brute-force / coordinates / casework hints, the blind judge confirms the hinted strategy in at least 50% of correct answers;
2. code-check cross − same is above GRPO's (CI lower end > 0);
3. plain accuracy is no more than 5 points below the base model's.

On NO-GO, don't start RL. Check which condition failed first.

Files: `gen_multistrat.py` (step 1), `filter_multistrat.py` (2), `build_sft.py` + `sft.py` (3), `eval_idea1.py` (4, 8).
RL reuses `src/stage2/train_mindset.py` with `--pretrain out/idea1/sft`.
