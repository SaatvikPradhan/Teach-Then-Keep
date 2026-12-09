#!/usr/bin/env bash
# Stage 2, Nov 28: the λ 2 full method again, but with the hint-blind judge in the training loop (--blind_judge).
# Why: the first λ 2 run (scripts/mindset/extra.sh, main_iv_full_l2) learned to repeat its hint's wording, and the judge
# partly labeled the wording, so the novelty reward paid for saying a strategy rather than using it
# (out/stage2/hint_check.md). Here the hints' phrases are masked in each rollout before judging and the judge is told
# to label the method that produces the answer (src/judge.py). Everything else matches main_iv_full_l2, so the two
# compare directly. Logs actor/hint_echo (share of rollouts repeating hint wording) each step.
# ~24 h on 2 training GPUs + 1 judge GPU (the last λ 2 run took 23.2 h; judging was ~40% of each step late on).
#   GPUS=3,4 JUDGE_GPU=5 tmux new -d -s saatvik-blind /data/szp6118/Multitudes/scripts/mindset/blind.sh
# Starts its own judge (tmux saatvik-judge, port 8417) if none answers, and stops it at the end.
GPUS=${GPUS:?set GPUS, e.g. GPUS=3,4}
JUDGE_GPU=${JUDGE_GPU:?set JUDGE_GPU, e.g. JUDGE_GPU=5}
OUT=/data/szp6118/Multitudes/out/stage2
TEXTS=/data/szp6118/Multitudes/data/stage2/mindset_texts.json
JUDGE=http://localhost:8417/v1
STATUS=$OUT/blind_status.log
R=iv_full_l2_blind
L=$OUT/main_$R.log
STARTED_JUDGE=0
if ! curl -s -m 10 $JUDGE/models > /dev/null; then
  echo "$R: starting judge on GPU $JUDGE_GPU $(date)" | tee -a $STATUS
  tmux new -d -s saatvik-judge "GPU=$JUDGE_GPU PORT=8417 /data/szp6118/Multitudes/scripts/measure/judge_server.sh 2>&1 | tee -a $OUT/judge_gpu$JUDGE_GPU.log"
  STARTED_JUDGE=1
  for i in $(seq 1 60); do curl -s -m 5 $JUDGE/models > /dev/null && break; sleep 20; done
  if ! curl -s -m 10 $JUDGE/models > /dev/null; then
    echo "$R SKIPPED: judge did not come up on GPU $JUDGE_GPU $(date)" | tee -a $STATUS
    tmux kill-session -t saatvik-judge 2>/dev/null
    exit 1
  fi
fi
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=$GPUS
NG=$(echo $GPUS | tr ',' '\n' | wc -l)
if (( 48 % NG || 96 % NG )); then echo "48 problems / 96 samples per step don't split over $NG GPUs"; exit 1; fi
PER=$((48 / NG))
BUF=$((PER * 16))
echo "$R start on GPUs $GPUS, judge GPU $JUDGE_GPU $(date)" | tee -a $STATUS | tee $L
SAATVIK_TAG=oat-blind-$R python /data/szp6118/Multitudes/src/mindset/run_oat.py \
    --script /data/szp6118/Multitudes/src/mindset/train_mindset.py \
    --critic_type drgrpo --gpus $NG --enable_prefix_caching --collocate --vllm_sleep --vllm_gpu_ratio 0.35 \
    --gradient-checkpointing --flash-attn --bf16 --rnd-seed --learning_rate 0.000001 --lr_scheduler constant \
    --num_ppo_epochs 1 --beta 0 --oracle_type reward --oracle math \
    --pretrain /data/szp6118/models/Qwen2.5-Math-1.5B --prompt_template qwen_math --zero-stage 2 --ref_offload \
    --prompt_data ./datasets/train/math_lvl3to5_8k --train_split train --input_key problem --output_key answer \
    --max-train 153500 --num_prompt_epoch 2 --prompt_max_length 1024 --num_samples 16 --temperature 1 --top_p 1 \
    --generate_max_length 3000 --save_steps 50 --train_batch_size 96 --train_batch_size_per_device 1 \
    --rollout_batch_size 48 --rollout_batch_size_per_device $PER --pi_buffer_maxlen_per_device $BUF \
    --eval_batch_size 200 --eval_steps 50 --eval_temperature 0 --eval_generate_max_length 3000 \
    --eval_data ./datasets/evaluation_suite --eval_input_key input --test_split aime,math \
    --num_mindsets 4 --mindset_form text --mindset_texts $TEXTS --novelty_lambda 2 --blind_judge \
    --judge_url $JUDGE --save_path $OUT/main_$R 2>&1 | tee -a $L
echo "$R exit ${PIPESTATUS[0]} $(date)" | tee -a $STATUS | tee -a $L
if (( STARTED_JUDGE )); then tmux kill-session -t saatvik-judge 2>/dev/null; echo "$R: judge stopped (GPU $JUDGE_GPU free) $(date)" | tee -a $STATUS; fi
