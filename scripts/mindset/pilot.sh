#!/usr/bin/env bash
# Stage 2 pilot (t19): 30 steps of the full method (configuration iv) before the four main runs. Checks that the
# novelty reward works at scale and whether the 4 mindsets start to separate (actor/diff_cross_mindset vs
# actor/diff_same_mindset in the log; every judged group in out/stage2/pilot/*/types_actor*.jsonl).
# 4 mindset tokens (out/stage2/base_m4, distinct random init), lambda 0.5, G = 16 (4 per mindset), MATH levels 3-5.
# Policy on GPUs 4-6, judge on GPU 7 (scripts/measure/judge_server.sh). 48 problems per step = 768 rollouts, 8 SGD steps
# per step (train batch 96), 30 steps = 1,440 problems. Oat stops on rollouts, not problems: --max-train is also
# the rollout cap (max_queries), so 30 x 768 = 23,040 -> 23000 (the problem cap then covers all of MATH 3-5). Saves at steps 15 and 30; AIME + MATH-500 eval at the end.
#                                                                                                            ~3-4 h
#   tmux new -d -s saatvik-pilot /data/szp6118/Multitudes/scripts/mindset/pilot.sh
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache SAATVIK_TAG=oat-mind-pilot
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=4,5,6
L=/data/szp6118/Multitudes/out/stage2/pilot.log
echo "pilot start $(date)" | tee $L
python /data/szp6118/Multitudes/src/mindset/run_oat.py --script /data/szp6118/Multitudes/src/mindset/train_mindset.py \
    --critic_type drgrpo --gpus 3 --enable_prefix_caching --collocate --vllm_sleep --vllm_gpu_ratio 0.35 \
    --gradient-checkpointing --flash-attn --bf16 --rnd-seed --learning_rate 0.000001 --lr_scheduler constant \
    --num_ppo_epochs 1 --beta 0 --oracle_type reward --oracle math \
    --pretrain /data/szp6118/Multitudes/out/stage2/base_m4 --prompt_template qwen_math --zero-stage 2 --ref_offload \
    --prompt_data ./datasets/train/math_lvl3to5_8k --train_split train --input_key problem --output_key answer \
    --max-train 23000 --num_prompt_epoch 1 --prompt_max_length 1024 --num_samples 16 --temperature 1 --top_p 1 \
    --generate_max_length 3000 --save_steps 15 --train_batch_size 96 --train_batch_size_per_device 1 \
    --rollout_batch_size 48 --rollout_batch_size_per_device 16 --pi_buffer_maxlen_per_device 256 \
    --eval_batch_size 200 --eval_steps 1000 --eval_temperature 0 --eval_generate_max_length 3000 \
    --eval_data ./datasets/evaluation_suite --eval_input_key input --test_split aime,math \
    --num_mindsets 4 --mindset_form token --novelty_lambda 0.5 --judge_url http://localhost:8417/v1 \
    --save_path /data/szp6118/Multitudes/out/stage2/pilot 2>&1 | tee -a $L
echo "pilot exit ${PIPESTATUS[0]} $(date)" | tee -a $L
