#!/usr/bin/env bash
# Keep diversity through RL: RL runs from the Idea 1 SFT model on ONE GPU, same recipe as Saatvik's Idea 1 runs
# (scripts in /data/szp6118/Multitudes/scripts/idea1_rl.sh: Dr. GRPO, 48 problems x 16 rollouts per step, 200 steps,
# MATH L3-5, temperature 1, 3000 tokens, lr 1e-6). His run A (same, plain GRPO, beta 0) is the control.
#   RUN=E1   + KL to the SFT model (k3, --beta $BETA, default 0.05), Saatvik's train_mindset.py unchanged
#   RUN=E1b  same with BETA=0.01 (optional)
#   RUN=E2   + bonus for unlikely correct answers (src/keepdiv/train_unlikely.py, --unlikely_lambda $LAM, default 0.5)
# SMOKE=1: 2 steps into out/keepdiv/rl_smoke_<RUN>. Log out/keepdiv/rl_<RUN>.log, checkpoints every 50 steps in
# out/keepdiv/rl_<RUN>/debug_*/saved_models/step_*. Started by scripts/keepdiv_watch.sh when a GPU frees up.
#   RUN=E2 GPU=3 scripts/keepdiv_rl.sh
RUN=${RUN:?set RUN=E1, E1b or E2}
GPU=${GPU:?set GPU}
ME=/data/sjl6932/Multitudes
SZ=/data/szp6118/Multitudes
R1=/data/szp6118/understand-r1-zero
SFT=$SZ/out/idea1/sft
OUT=$ME/out/keepdiv
D=$OUT/data  # copies of his datasets: datasets.map writes cache files next to them, his folder is read-only
mkdir -p $OUT
case $RUN in
  E1)  SCRIPT=$SZ/src/stage2/train_mindset.py; EXTRA="--beta ${BETA:-0.05} --ref_pretrain $SFT" ;;
  E1b) SCRIPT=$SZ/src/stage2/train_mindset.py; EXTRA="--beta ${BETA:-0.01} --ref_pretrain $SFT" ;;
  E2)  SCRIPT=$ME/src/keepdiv/train_unlikely.py; EXTRA="--beta 0 --unlikely_lambda ${LAM:-0.5}" ;;  # Oat's default beta is 0.1
  *) echo "unknown RUN $RUN"; exit 1 ;;
esac
NAME=rl_$RUN; MAXTRAIN=153500; SAVE=50; EVAL=50
if [ "${SMOKE:-0}" = 1 ]; then NAME=rl_smoke_$RUN; MAXTRAIN=1536; SAVE=1; EVAL=1000; fi
INIT=$SFT
# RESUME=<step>: continue a stopped run from its saved weights at that step (Oat cannot restore optimizer or data
# position, so this restarts from those weights with a fresh Adam for the remaining 200 - step steps).
# Output rl_<RUN>_from<step>; its step k is step <step> + k of the full run (src/keepdiv/evaluate.py maps this).
if [ -n "${RESUME:-}" ]; then
  INIT=$(ls -d $OUT/rl_$RUN/debug_*/saved_models/step_$(printf %05d $RESUME) | head -1)
  [ -f "$INIT/model.safetensors" ] || { echo "no saved weights for $RUN step $RESUME"; exit 1; }
  NAME=rl_${RUN}_from$RESUME; MAXTRAIN=$(( (200 - RESUME) * 768 - 100 ))
fi
L=$OUT/$NAME.log
cd $OUT  # Oat writes nothing outside --save_path, but keep any stray files in our own folder
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/sjl6932/hf_cache VLLM_PROCESS_NAME_PREFIX=Seungkyu
export PYTHONPATH=$R1:$SZ/src:$SZ/src/stage2:$ME/src/keepdiv
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=$GPU
# same compilers as his runs (system gcc 13 is too new for nvcc): DeepSpeed fused_adam then matches his prebuilt one
export CC=/usr/local/anaconda3/bin/x86_64-conda-linux-gnu-cc CXX=/usr/local/anaconda3/bin/x86_64-conda-linux-gnu-c++
echo "$NAME start on GPU $GPU from $INIT: $EXTRA $(date)" | tee -a $L
python $SZ/src/stage2/run_oat.py --script $SCRIPT \
    --critic_type drgrpo --gpus 1 --enable_prefix_caching --collocate --vllm_sleep --vllm_gpu_ratio 0.35 \
    --gradient-checkpointing --flash-attn --bf16 --rnd-seed --learning_rate 0.000001 --lr_scheduler constant \
    --num_ppo_epochs 1 --oracle_type reward --oracle math \
    --pretrain $INIT --prompt_template qwen_math --zero-stage 2 --ref_offload \
    --prompt_data $D/math_lvl3to5_8k --train_split train --input_key problem --output_key answer \
    --max-train $MAXTRAIN --num_prompt_epoch 2 --prompt_max_length 1024 --num_samples 16 --temperature 1 --top_p 1 \
    --generate_max_length 3000 --save_steps $SAVE --train_batch_size 96 --train_batch_size_per_device 1 \
    --rollout_batch_size 48 --rollout_batch_size_per_device 48 --pi_buffer_maxlen_per_device 768 \
    --eval_batch_size 200 --eval_steps $EVAL --eval_temperature 0 --eval_generate_max_length 3000 \
    --eval_data $D/evaluation_suite --eval_input_key input --test_split aime,math \
    --num_mindsets 0 --novelty_lambda 0 $EXTRA --save_path $OUT/$NAME 2>&1 | tee -a $L
rc=${PIPESTATUS[0]}
echo "$NAME exit $rc $(date)" | tee -a $L
exit $rc
