#!/usr/bin/env bash
# 14B scale-up (Dec 12), after the Option C data (scripts/ttk/optc.sh -> data/optc/sft.jsonl):
#   1. LoRA SFT of Qwen2.5-14B on the Option C set (rank 64, lr 1e-4, 2 epochs) on $TRAIN  -> out/scale/sft14
#   2. SFT check on MATH-500 (text, plain + the 4 fixed hints), generation $TRAIN, judge $JUDGE_GPU -> out/scale/eval.md
#   3. RL smoke test (2 steps, LoRA, ZeRO-3, run BC with its judge) -> out/scale/14b/rl_smoke_BC
# Stops at the first failure. Log out/scale/run14.log.
#   tmux new -d -s saatvik-scale14 "env TRAIN=2,3 JUDGE_GPU=5 /data/szp6118/Multitudes/scripts/scale/run14.sh"
TRAIN=${TRAIN:-2,3}
JUDGE_GPU=${JUDGE_GPU:-5}
STEPS=${STEPS:-sft,eval,smoke}
cd /data/szp6118/Multitudes
mkdir -p out/scale/14b
LOG=out/scale/run14.log
BASE=/data/szp6118/hf_cache/hub/models--Qwen--Qwen2.5-14B/snapshots/97e1e76335b7017d8f67c08a19d103c0504298c9
set -o pipefail
if [[ $STEPS == *sft* ]] && [ ! -f out/scale/sft14/config.json ]; then
  [ -f data/optc/sft.jsonl ] || { echo "no data/optc/sft.jsonl $(date)" | tee -a $LOG; exit 1; }
  echo "run14: 1/3 LoRA SFT on GPUs $TRAIN $(date)" | tee -a $LOG
  NG=$(echo $TRAIN | tr ',' '\n' | wc -l)
  CUDA_VISIBLE_DEVICES=$TRAIN HF_HOME=/data/szp6118/hf_cache /data/szp6118/conda-envs/cbd/bin/torchrun \
    --nproc_per_node $NG --master_port 29551 src/ttk/sft.py --base $BASE --data data/optc/sft.jsonl \
    --out out/scale/sft14 --lora-rank 64 --lr 1e-4 --micro 2 --tag scale14-sft 2>&1 | tee -a $LOG \
    || { echo "run14: SFT failed $(date)" | tee -a $LOG; exit 1; }
fi
if [[ $STEPS == *eval* ]]; then
  echo "run14: 2/3 SFT check $(date)" | tee -a $LOG
  env GEN_GPU=$TRAIN JUDGE_GPU=$JUDGE_GPU MODELS=sft14 EVAL_KINDS=text EVAL_DIR=$PWD/out/scale/eval \
    EVAL_REPORT=$PWD/out/scale/eval.md scripts/ttk/eval.sh 2>&1 | tee -a $LOG || { echo "run14: eval failed $(date)" | tee -a $LOG; exit 1; }
fi
if [[ $STEPS == *smoke* ]]; then
  echo "run14: 3/3 RL smoke (BC, LoRA) $(date)" | tee -a $LOG
  env SMOKE=1 RUN=BC GPUS=$TRAIN JUDGE_GPU=$JUDGE_GPU SFT=$PWD/out/scale/sft14 OUT=$PWD/out/scale/14b LORA=64 ZERO=3 \
    RATIO=0.55 LR=0.00001 scripts/ttk/rl.sh 2>&1 | tee -a $LOG
fi
echo "run14: done (GPUs $TRAIN, $JUDGE_GPU free) $(date)" | tee -a $LOG
