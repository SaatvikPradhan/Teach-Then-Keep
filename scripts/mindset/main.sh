#!/usr/bin/env bash
# Stage 2 (t19): the four main runs of proposal 6.2, one after another on GPUs 4-6 (judge on GPU 7 for the novelty runs,
# scripts/measure/judge_server.sh, tmux saatvik-judge). Same recipe as scripts/mindset/pilot.sh except:
#   - mindsets are TEXT (data/stage2/mindset_texts.json: the four "Solve this by ..." lines that were the only thing
#     that shifted strategy types in Stage 1, +0.011), added at the end of the user turn; the token form did nothing
#     in Stage 1 or in the 30-step pilot. So all four runs start from the plain Qwen2.5-Math-1.5B base.
#   - 200 steps: 48 problems x 16 rollouts = 768 rollouts per step. Oat stops once rollouts > max_queries (= --max-train),
#     so 200 x 768 = 153,600 -> 153500. MATH 3-5 has 8,523 problems = ~177 steps per pass, hence --num_prompt_epoch 2.
#   - eval (AIME + MATH-500, greedy, no mindset) and a checkpoint every 50 steps.
# Order: (iv) full method first (its type log shows early whether the text mindsets separate), then (i), (iii), (ii).
# ~17 h per novelty run, ~11 h per run without, ~2.5 days in all.
#   tmux new -d -s saatvik-main /data/szp6118/Multitudes/scripts/mindset/main.sh
# One run only:  RUNS="i_grpo" scripts/mindset/main.sh
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=4,5,6
OUT=/data/szp6118/Multitudes/out/stage2
TEXTS=/data/szp6118/Multitudes/data/stage2/mindset_texts.json
JUDGE=http://localhost:8417/v1
STATUS=$OUT/main_status.log
RUNS=${RUNS:-"iv_full i_grpo iii_novelty ii_mindsets"}

declare -A FLAGS=(
  [iv_full]="--num_mindsets 4 --mindset_form text --mindset_texts $TEXTS --novelty_lambda 0.5"
  [i_grpo]="--num_mindsets 0 --novelty_lambda 0"
  [iii_novelty]="--num_mindsets 0 --novelty_lambda 0.5"
  [ii_mindsets]="--num_mindsets 4 --mindset_form text --mindset_texts $TEXTS --novelty_lambda 0"
)

for R in $RUNS; do
  L=$OUT/main_$R.log
  if [[ "${FLAGS[$R]}" == *"novelty_lambda 0.5"* ]] && ! curl -s -m 10 $JUDGE/models > /dev/null; then
    echo "$R SKIPPED: judge not answering at $JUDGE $(date)" | tee -a $STATUS
    continue
  fi
  echo "$R start $(date)" | tee -a $STATUS | tee $L
  SAATVIK_TAG=oat-main-$R python /data/szp6118/Multitudes/src/mindset/run_oat.py \
      --script /data/szp6118/Multitudes/src/mindset/train_mindset.py \
      --critic_type drgrpo --gpus 3 --enable_prefix_caching --collocate --vllm_sleep --vllm_gpu_ratio 0.35 \
      --gradient-checkpointing --flash-attn --bf16 --rnd-seed --learning_rate 0.000001 --lr_scheduler constant \
      --num_ppo_epochs 1 --beta 0 --oracle_type reward --oracle math \
      --pretrain /data/szp6118/models/Qwen2.5-Math-1.5B --prompt_template qwen_math --zero-stage 2 --ref_offload \
      --prompt_data ./datasets/train/math_lvl3to5_8k --train_split train --input_key problem --output_key answer \
      --max-train 153500 --num_prompt_epoch 2 --prompt_max_length 1024 --num_samples 16 --temperature 1 --top_p 1 \
      --generate_max_length 3000 --save_steps 50 --train_batch_size 96 --train_batch_size_per_device 1 \
      --rollout_batch_size 48 --rollout_batch_size_per_device 16 --pi_buffer_maxlen_per_device 256 \
      --eval_batch_size 200 --eval_steps 50 --eval_temperature 0 --eval_generate_max_length 3000 \
      --eval_data ./datasets/evaluation_suite --eval_input_key input --test_split aime,math \
      ${FLAGS[$R]} --judge_url $JUDGE --save_path $OUT/main_$R 2>&1 | tee -a $L
  echo "$R exit ${PIPESTATUS[0]} $(date)" | tee -a $STATUS | tee -a $L
done
echo "all done $(date)" | tee -a $STATUS
