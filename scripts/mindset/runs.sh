#!/usr/bin/env bash
# Stage 2 (t19): the main runs, same recipe as scripts/mindset/main.sh but on any set of training GPUs (GPUS, default
# 4,5,6). Used from Nov 23 for runs 2-4 on GPUs 5,6 (GPU 4 freed for another task; judge stays on GPU 7).
# The global batch is the same at any GPU count, so runs stay comparable: 48 problems x 16 rollouts per step, split
# over the GPUs (rollout_batch_size_per_device = 48 / #GPUs, policy buffer = that x 16 so no rollout is dropped), and
# 96 samples per SGD step. Fewer GPUs only make each step slower (~1.5x on 2 GPUs).
#   tmux new -d -s saatvik-main2 "env GPUS=5,6 RUNS='i_grpo iii_novelty ii_mindsets' /data/szp6118/Multitudes/scripts/mindset/runs.sh"
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
GPUS=${GPUS:-4,5,6}
export CUDA_VISIBLE_DEVICES=$GPUS
NG=$(echo $GPUS | tr ',' '\n' | wc -l)
if (( 48 % NG || 96 % NG )); then echo "48 problems / 96 samples per step don't split over $NG GPUs"; exit 1; fi
PER=$((48 / NG))
BUF=$((PER * 16))
OUT=/data/szp6118/Multitudes/out/stage2
TEXTS=/data/szp6118/Multitudes/data/stage2/mindset_texts.json
JUDGE=http://localhost:8417/v1
STATUS=$OUT/main_status.log
RUNS=${RUNS:-"iv_full i_grpo iii_novelty ii_mindsets"}
SUF=${SUF:-}  # Dec 2: extra seeds save to main_<run><SUF> (e.g. SUF=_seed2); --rnd-seed gives a new seed each run

declare -A FLAGS=(
  [iv_full]="--num_mindsets 4 --mindset_form text --mindset_texts $TEXTS --novelty_lambda 0.5"
  [i_grpo]="--num_mindsets 0 --novelty_lambda 0"
  [iii_novelty]="--num_mindsets 0 --novelty_lambda 0.5"
  [ii_mindsets]="--num_mindsets 4 --mindset_form text --mindset_texts $TEXTS --novelty_lambda 0"
)

for R in $RUNS; do
  L=$OUT/main_$R$SUF.log
  if [[ "${FLAGS[$R]}" == *"novelty_lambda 0.5"* ]] && ! curl -s -m 10 $JUDGE/models > /dev/null; then
    echo "$R SKIPPED: judge not answering at $JUDGE $(date)" | tee -a $STATUS
    continue
  fi
  echo "$R$SUF start on GPUs $GPUS $(date)" | tee -a $STATUS | tee $L
  SAATVIK_TAG=oat-main-$R$SUF python /data/szp6118/Multitudes/src/mindset/run_oat.py \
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
      ${FLAGS[$R]} --judge_url $JUDGE --save_path $OUT/main_$R$SUF 2>&1 | tee -a $L
  echo "$R exit ${PIPESTATUS[0]} $(date)" | tee -a $STATUS | tee -a $L
done
echo "all done $(date)" | tee -a $STATUS
