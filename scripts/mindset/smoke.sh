#!/usr/bin/env bash
# Stage 2 (t16): smoke test of plain Dr. GRPO with the Oat-Zero recipe on Qwen2.5-Math-1.5B, GPUs 5-7. Same settings
# as the repo's 1.5B qwen_math example (examples/qwen2.5-math-1.5b.sh) except: 3 GPUs instead of 8, 48 prompts per
# rollout instead of 128, 2 rollout steps (96 prompts), eval on AIME only, no wandb.                    ~15-20 min
#   tmux new -d -s saatvik-s2smoke /data/szp6118/Multitudes/scripts/mindset/smoke.sh
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache SAATVIK_TAG=oat-smoke
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=5,6,7
mkdir -p /data/szp6118/Multitudes/out/stage2
python /data/szp6118/Multitudes/src/mindset/run_oat.py \
    --critic_type drgrpo --gpus 3 --enable_prefix_caching --collocate --vllm_sleep --vllm_gpu_ratio 0.35 \
    --gradient-checkpointing --flash-attn --bf16 --rnd-seed --learning_rate 0.000001 --lr_scheduler constant \
    --num_ppo_epochs 1 --beta 0 --oracle_type reward --oracle math \
    --pretrain /data/szp6118/models/Qwen2.5-Math-1.5B --prompt_template qwen_math --zero-stage 2 --ref_offload \
    --prompt_data ./datasets/train/math_lvl3to5_8k --train_split train --input_key problem --output_key answer \
    --max-train 96 --num_prompt_epoch 1 --prompt_max_length 1024 --num_samples 8 --temperature 1 --top_p 1 \
    --generate_max_length 3000 --save_steps -1 --train_batch_size 48 --train_batch_size_per_device 1 \
    --rollout_batch_size 48 --rollout_batch_size_per_device 16 --pi_buffer_maxlen_per_device 128 \
    --eval_batch_size 200 --eval_steps 1000 --eval_temperature 0 --eval_generate_max_length 3000 \
    --eval_data ./datasets/evaluation_suite --eval_input_key input --test_split aime \
    --save_path /data/szp6118/Multitudes/out/stage2/smoke 2>&1 | tee /data/szp6118/Multitudes/out/stage2/smoke.log
echo "smoke exit ${PIPESTATUS[0]} $(date)" | tee -a /data/szp6118/Multitudes/out/stage2/smoke.log
