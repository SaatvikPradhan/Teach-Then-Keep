#!/usr/bin/env bash
# Stage 2 (t19), extra run, Nov 24: the full method with a 4x bigger novelty weight (lambda 2 instead of 0.5).
# Why: run 1 (full method, lambda 0.5) kept no more strategy variety than plain GRPO. Late in run 1 the mean novelty
# score was ~0.08, so a "different" correct answer earned only ~4% more reward than a repeat (r = c (1 + lambda nu));
# lambda 2 makes that ~16% on average and up to 3x for an answer unlike all others. Same recipe as
# scripts/stage2_runs.sh otherwise, so it compares directly with run 1 (main_iv_full).
# GPUs 3,4 for training; it shares the judge on GPU 7 (port 8417) with run 3 until that ends (~Wed 1:30 AM), then has
# it alone while run 4 (lambda 0) trains. Its own status log and process tag (oat-extra-*), so the main loop's
# watchers (scripts/ckpt_eval_after.sh) don't wait on it.
#   tmux new -d -s saatvik-extra /data/szp6118/Multitudes/scripts/stage2_extra.sh
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
GPUS=${GPUS:-3,4}
export CUDA_VISIBLE_DEVICES=$GPUS
NG=$(echo $GPUS | tr ',' '\n' | wc -l)
if (( 48 % NG || 96 % NG )); then echo "48 problems / 96 samples per step don't split over $NG GPUs"; exit 1; fi
PER=$((48 / NG))
BUF=$((PER * 16))
OUT=/data/szp6118/Multitudes/out/stage2
TEXTS=/data/szp6118/Multitudes/data/stage2/mindset_texts.json
JUDGE=http://localhost:8417/v1
STATUS=$OUT/extra_status.log
R=iv_full_l2
L=$OUT/main_$R.log
if ! curl -s -m 10 $JUDGE/models > /dev/null; then
  echo "$R SKIPPED: judge not answering at $JUDGE $(date)" | tee -a $STATUS
  exit 1
fi
echo "$R start on GPUs $GPUS $(date)" | tee -a $STATUS | tee $L
SAATVIK_TAG=oat-extra-$R python /data/szp6118/Multitudes/src/stage2/run_oat.py \
    --script /data/szp6118/Multitudes/src/stage2/train_mindset.py \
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
    --num_mindsets 4 --mindset_form text --mindset_texts $TEXTS --novelty_lambda 2 \
    --judge_url $JUDGE --save_path $OUT/main_$R 2>&1 | tee -a $L
echo "$R exit ${PIPESTATUS[0]} $(date)" | tee -a $STATUS | tee -a $L
