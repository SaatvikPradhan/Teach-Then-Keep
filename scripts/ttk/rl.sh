#!/usr/bin/env bash
# Idea 1 RL (Dec 3): Stage 2's Dr. GRPO recipe (scripts/mindset/runs.sh: 48 problems x 16 rollouts per step, 200 steps,
# MATH L3-5, temperature 1, 3000 tokens) started from the multi-strategy SFT model (out/idea1/sft) instead of the base.
#   RUN=A  SFT -> plain GRPO (no hints, no novelty)                 baseline; needs no judge
#   RUN=B  SFT -> 4 text hints + novelty lambda 2, hint-blind judge  the method; needs the judge on $JUDGE_GPU
#   RUN=C  SFT -> 4 text hints, no novelty                          optional ablation (hints alone); no judge
#   RUN=D  run B fixed (Dec 4): lambda 1, 25% of problems with no hint (plain reward; --nohint_frac), hint-blind judge
#          (run B kept variety but MATH-500 stayed at 62% by step 50 vs run A's 69%)
# Same global batch on any number of training GPUs ($GPUS), so 1-GPU and 2-GPU runs compare. With 2 GPUs in total:
#   A: GPUS=3,4 (~13 h)      B: GPUS=3 JUDGE_GPU=4 (~35-40 h, 1 training GPU)
# SMOKE=1: 2 steps only, saves to out/idea1/rl_smoke_<RUN> (checks memory/judge on 1 GPU; ~20-30 min incl. loading).
#   tmux new -d -s saatvik-idea1-A "env RUN=A GPUS=3,4 /data/szp6118/Multitudes/scripts/ttk/rl.sh"
#   tmux new -d -s saatvik-idea1-B "env RUN=B GPUS=3 JUDGE_GPU=4 /data/szp6118/Multitudes/scripts/ttk/rl.sh"
# Dec 12, scale-up + Option C: SFT=<model dir> OUT=<dir> override the defaults; LORA=<rank> trains LoRA adapters
# (alpha 2 x rank; weights merged for vLLM by train_mindset.py); RATIO (vLLM memory share, default 0.35), ZERO (ZeRO
# stage, default 2), LR (default 1e-6). RUN=AC / BC: plain GRPO / the method with Option C per-problem hints
# (data/optc/applicable.jsonl). 14B: LORA=64 ZERO=3 RATIO=0.55 LR=1e-5 (scripts/scale/rl14.sh).
# Log out/idea1/rl_<RUN>.log; checkpoints every 50 steps in out/idea1/rl_<RUN>/debug_*/saved_models/step_*.
RUN=${RUN:?set RUN=A, B, C or D}
GPUS=${GPUS:?set GPUS, e.g. GPUS=3,4}
SFT=${SFT:-/data/szp6118/Multitudes/out/idea1/sft}
TEXTS=/data/szp6118/Multitudes/data/stage2/mindset_texts.json
OUT=${OUT:-/data/szp6118/Multitudes/out/idea1}
PTYPES=/data/szp6118/Multitudes/data/optc/applicable.jsonl
JUDGE_PORT=${JUDGE_PORT:-8424}  # another port reuses a judge already up there (e.g. 8423, the eval judge)
JUDGE=http://localhost:$JUDGE_PORT/v1
[ -f $SFT/config.json ] || { echo "no SFT model at $SFT"; exit 1; }
declare -A FLAGS=(
  [A]="--num_mindsets 0 --novelty_lambda 0"
  [B]="--num_mindsets 4 --mindset_form text --mindset_texts $TEXTS --novelty_lambda 2 --blind_judge"
  [C]="--num_mindsets 4 --mindset_form text --mindset_texts $TEXTS --novelty_lambda 0"
  [D]="--num_mindsets 4 --mindset_form text --mindset_texts $TEXTS --novelty_lambda 1 --blind_judge --nohint_frac 0.25"
  [N]="--num_mindsets 0 --novelty_lambda 2 --blind_judge"
  [AC]="--num_mindsets 0 --novelty_lambda 0"   # Dec 12: Option C baseline (plain GRPO from the Option C SFT model)
  [BC]="--num_mindsets 4 --mindset_form text --novelty_lambda 2 --blind_judge --problem_types $PTYPES"  # Option C method   # Dec 7: DARLING/Poly-EPO-style: novelty vs the other rollouts, no hints
)
[ -n "${FLAGS[$RUN]}" ] || { echo "unknown RUN $RUN"; exit 1; }
NAME=rl_$RUN${TAG:-}; MAXTRAIN=153500; SAVE=50; EVAL=50
if [ "${SMOKE:-0}" = 1 ]; then NAME=rl_smoke_$RUN; MAXTRAIN=1536; SAVE=1; EVAL=1000; fi
L=$OUT/$NAME.log
STARTED=0
if [[ "$RUN" =~ ^(B|D|N|BC)$ ]] && ! curl -s -m 5 $JUDGE/models > /dev/null; then
  JUDGE_GPU=${JUDGE_GPU:?run $RUN needs JUDGE_GPU}
  tmux new -d -s saatvik-idea1-judge "GPU=$JUDGE_GPU PORT=$JUDGE_PORT /data/szp6118/Multitudes/scripts/measure/judge_server.sh 2>&1 | tee -a $OUT/rl_judge.log"
  STARTED=1
  echo "$NAME: judge starting on GPU $JUDGE_GPU $(date)" | tee -a $L
  for i in $(seq 1 90); do curl -s -m 5 $JUDGE/models > /dev/null && break; sleep 20; done
  curl -s -m 5 $JUDGE/models > /dev/null || { echo "$NAME: judge did not come up $(date)" | tee -a $L; tmux kill-session -t saatvik-idea1-judge; exit 1; }
fi
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache VLLM_PROCESS_NAME_PREFIX=Saatvik
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=$GPUS
NG=$(echo $GPUS | tr ',' '\n' | wc -l)
if (( 48 % NG || 96 % NG )); then echo "48 problems / 96 samples per step don't split over $NG GPUs"; exit 1; fi
PER=$((48 / NG))
BUF=$((PER * 16))
echo "$NAME start on GPUs $GPUS $(date)" | tee -a $L
SAATVIK_TAG=oat-idea1-$NAME python /data/szp6118/Multitudes/src/mindset/run_oat.py \
    --script /data/szp6118/Multitudes/src/mindset/train_mindset.py \
    --critic_type drgrpo --gpus $NG --enable_prefix_caching --collocate --vllm_sleep --vllm_gpu_ratio ${RATIO:-0.35} \
    --gradient-checkpointing --flash-attn --bf16 --rnd-seed --learning_rate ${LR:-0.000001} --lr_scheduler constant \
    --num_ppo_epochs 1 --beta 0 --oracle_type reward --oracle math \
    --pretrain $SFT --prompt_template qwen_math --zero-stage ${ZERO:-2} ${LORA:+--lora_rank $LORA --lora_alpha $((2 * ${LORA:-0}))} --ref_offload \
    --prompt_data ./datasets/train/math_lvl3to5_8k --train_split train --input_key problem --output_key answer \
    --max-train $MAXTRAIN --num_prompt_epoch 2 --prompt_max_length 1024 --num_samples 16 --temperature 1 --top_p 1 \
    --generate_max_length 3000 --save_steps $SAVE --train_batch_size 96 --train_batch_size_per_device 1 \
    --rollout_batch_size 48 --rollout_batch_size_per_device $PER --pi_buffer_maxlen_per_device $BUF \
    --eval_batch_size 200 --eval_steps $EVAL --eval_temperature 0 --eval_generate_max_length 3000 \
    --eval_data ./datasets/evaluation_suite --eval_input_key input --test_split aime,math \
    ${FLAGS[$RUN]} --judge_url $JUDGE --save_path $OUT/$NAME 2>&1 | tee -a $L
echo "$NAME exit ${PIPESTATUS[0]} $(date)" | tee -a $L
(( STARTED )) && tmux kill-session -t saatvik-idea1-judge && echo "$NAME: judge stopped (GPU $JUDGE_GPU free) $(date)" | tee -a $L
