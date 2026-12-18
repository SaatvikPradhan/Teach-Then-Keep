#!/usr/bin/env bash
# Prior-method baselines (src/baselines/train_baselines.py) on ONE training GPU, from the multi-strategy fine-tuned
# model, with the same recipe as scripts/ttk/rl.sh ( Dr. GRPO, 48 problems x 16 rollouts per
# step, 200 steps, MATH L3-5, temperature 1, 3000 tokens, lr 1e-6, KL 0, one PPO epoch, plain prompts).
#   RUN=UL  unlikeliness reward (He et al. 2025), beta_rank 0.25                          no judge
#   RUN=OB  outcome-based exploration, Batch (Song et al. 2025), c 0.2, answer masked     no judge
#   RUN=PE  Poly-EPO set advantage (Orney et al. 2026), n 4, hint-blind 27B type judge    judge at $JUDGE_PORT
#   RUN=DA  DARLING multiplicative diversity (Li et al. 2025), hint-blind 27B type judge  judge at $JUDGE_PORT
# The judge is scripts/phase1_judge.sh (Qwen3.5-27B, same server settings as scripts/ttk/rl.sh), e.g.
#   GPU=4 PORT=8430 tmux new -d -s seungkyu-judge-bl scripts/phase1_judge.sh
# SMOKE=1: 2 steps into out/baselines/rl_smoke_<RUN>. Log out/baselines/rl_<RUN>.log; checkpoints every 50 steps in
# out/baselines/rl_<RUN>/debug_*/saved_models/step_*. Full resumable checkpoints (model, optimizer, step counters, data
# order) every $CKPT steps (default 5, last 2 kept) in out/baselines/rl_<RUN>/debug_*/resume/. RESUME=1 continues from
# the newest one of this RUN (a fresh debug_* dir holds the rest of the run); RESUME=<path> from a given one.
#   RUN=PE GPU=0 JUDGE_PORT=8430 scripts/baselines/rl_prior.sh
RUN=${RUN:?set RUN=UL, OB, PE or DA}
GPU=${GPU:?set GPU}
ME=/data/szp6118/Multitudes   # this repo
SZ=$ME
R1=/scratch/szp6118/other/understand-r1-zero
SFT=$SZ/out/idea1/sft
OUT=$ME/out/baselines
D=$R1/datasets/train; E=$R1/datasets  # Oat-Zero datasets from understand-r1-zero
JUDGE=http://localhost:${JUDGE_PORT:-8430}/v1
mkdir -p $OUT
case $RUN in
  UL) EXTRA="--baseline unlikely --rank_penalty ${BETA_RANK:-0.25}" ;;
  OB) EXTRA="--baseline outcome --bonus_coef ${COEF:-0.2}" ;;
  PE) EXTRA="--baseline polyepo --set_size 4 --blind_judge --judge_url $JUDGE" ;;
  DA) EXTRA="--baseline darling --darling_floor 0.1 --blind_judge --judge_url $JUDGE" ;;
  *) echo "unknown RUN $RUN"; exit 1 ;;
esac
if [[ "$RUN" =~ ^(PE|DA)$ ]] && ! curl -s -m 5 $JUDGE/models > /dev/null; then echo "no judge at $JUDGE"; exit 1; fi
NAME=rl_$RUN${TAG:-}; MAXTRAIN=153500; SAVE=50; EVAL=50
CKPT=${CKPT:-5}
if [ "${SMOKE:-0}" = 1 ]; then NAME=rl_smoke_$RUN; MAXTRAIN=${SMOKE_TRAIN:-1536}; SAVE=1000; EVAL=1000; fi
RES=""
if [ "${RESUME:-}" = 1 ]; then
  RES=$(ls -td $OUT/$NAME/debug_*/resume 2>/dev/null | while read d; do [ -f $d/latest_state ] && echo $d && break; done)
  [ -n "$RES" ] || { echo "RESUME=1 but no checkpoint under $OUT/$NAME"; exit 1; }
elif [ -n "${RESUME:-}" ]; then RES=$RESUME; fi
[ -n "$RES" ] && EXTRA="$EXTRA --resume_from $RES"
L=$OUT/$NAME.log
cd $OUT
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/sjl6932/hf_cache VLLM_PROCESS_NAME_PREFIX=Seungkyu
export PYTHONPATH=$R1:$SZ/src:$SZ/src/mindset:$ME/src/baselines
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=$GPU
# same compilers as his runs (system gcc 13 is too new for nvcc): DeepSpeed fused_adam then builds
export CC=/usr/local/anaconda3/bin/x86_64-conda-linux-gnu-cc CXX=/usr/local/anaconda3/bin/x86_64-conda-linux-gnu-c++
echo "$NAME start on GPU $GPU: $EXTRA $(date)" | tee -a $L
python $SZ/src/mindset/run_oat.py --script $ME/src/baselines/train_baselines.py \
    --critic_type drgrpo --gpus 1 --enable_prefix_caching --collocate --vllm_sleep --vllm_gpu_ratio 0.35 \
    --gradient-checkpointing --flash-attn --bf16 --rnd-seed --learning_rate 0.000001 --lr_scheduler constant \
    --num_ppo_epochs 1 --beta 0 --oracle_type reward --oracle math \
    --pretrain $SFT --prompt_template qwen_math --zero-stage 2 --ref_offload \
    --prompt_data $D/math_lvl3to5_8k --train_split train --input_key problem --output_key answer \
    --max-train $MAXTRAIN --num_prompt_epoch 2 --prompt_max_length 1024 --num_samples 16 --temperature 1 --top_p 1 \
    --generate_max_length 3000 --save_steps $SAVE --train_batch_size 96 --train_batch_size_per_device 1 \
    --rollout_batch_size 48 --rollout_batch_size_per_device 48 --pi_buffer_maxlen_per_device 768 \
    --eval_batch_size 200 --eval_steps $EVAL --eval_temperature 0 --eval_generate_max_length 3000 \
    --eval_data $E/evaluation_suite --eval_input_key input --test_split aime,math \
    --num_mindsets 0 --novelty_lambda 0 --ckpt_every $CKPT $EXTRA --save_path $OUT/$NAME 2>&1 | tee -a $L
rc=${PIPESTATUS[0]}
echo "$NAME exit $rc $(date)" | tee -a $L
exit $rc
