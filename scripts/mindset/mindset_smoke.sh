#!/usr/bin/env bash
# Stage 2 (t17-t18): smoke test of the full method (configuration iv): 4 mindset tokens, novelty reward lambda 0.5
# from the type judge served on GPU 7 (scripts/measure/judge_server.sh), G = 16 rollouts per problem (4 per mindset).
# Policy on GPUs 5-6, 32 problems per step, 2 steps, AIME eval only, no wandb.                           ~15 min
#   tmux new -d -s saatvik-s2mind /data/szp6118/Multitudes/scripts/mindset/mindset_smoke.sh
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache SAATVIK_TAG=oat-mind-smoke
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=5,6
L=/data/szp6118/Multitudes/out/stage2/mind_smoke.log
python /data/szp6118/Multitudes/src/mindset/run_oat.py --script /data/szp6118/Multitudes/src/mindset/train_mindset.py \
    --critic_type drgrpo --gpus 2 --enable_prefix_caching --collocate --vllm_sleep --vllm_gpu_ratio 0.35 \
    --gradient-checkpointing --flash-attn --bf16 --rnd-seed --learning_rate 0.000001 --lr_scheduler constant \
    --num_ppo_epochs 1 --beta 0 --oracle_type reward --oracle math \
    --pretrain /data/szp6118/Multitudes/out/stage2/base_m4 --prompt_template qwen_math --zero-stage 2 --ref_offload \
    --prompt_data ./datasets/train/math_lvl3to5_8k --train_split train --input_key problem --output_key answer \
    --max-train 64 --num_prompt_epoch 1 --prompt_max_length 1024 --num_samples 16 --temperature 1 --top_p 1 \
    --generate_max_length 3000 --save_steps -1 --train_batch_size 64 --train_batch_size_per_device 1 \
    --rollout_batch_size 32 --rollout_batch_size_per_device 16 --pi_buffer_maxlen_per_device 256 \
    --eval_batch_size 200 --eval_steps 1000 --eval_temperature 0 --eval_generate_max_length 3000 \
    --eval_data ./datasets/evaluation_suite --eval_input_key input --test_split aime \
    --num_mindsets 4 --mindset_form token --novelty_lambda 0.5 --judge_url http://localhost:8417/v1 \
    --save_path /data/szp6118/Multitudes/out/stage2/mind_smoke 2>&1 | tee $L
echo "smoke exit ${PIPESTATUS[0]} $(date)" | tee -a $L
