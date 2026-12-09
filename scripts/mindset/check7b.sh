#!/usr/bin/env bash
# Nov 26: before any 7B training, check whether Qwen2.5-Math-7B follows the four text hints at all (the 1.5B base:
# cross - same +0.018, n.s.) and how much plain RL narrows strategies at 7B (the released Oat-Zero-7B).
# Same sampling and judging as src/mindset/ckpt_eval.py (MATH-500; hints = 4 per hint, plain = 16, temperature 1).
# Sampling on GPU 6; judge on GPU 7 (tmux saatvik-judge, port 8417). Results: out/stage2/ckpt_eval_7b/report.md
#   tmux new -d -s saatvik-check7b /data/szp6118/Multitudes/scripts/mindset/check7b.sh     (log out/stage2/check7b.log)
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CKPT_EVAL_DIR=/data/szp6118/Multitudes/out/stage2/ckpt_eval_7b
mkdir -p $CKPT_EVAL_DIR
E=/data/szp6118/Multitudes/src/mindset/ckpt_eval.py
LOG=/data/szp6118/Multitudes/out/stage2/check7b.log
BASE7=/data/szp6118/hf_cache/hub/models--Qwen--Qwen2.5-Math-7B/snapshots/b101308fe89651ea5ce025f25317fea6fc07e96e
OZ7=/data/szp6118/hf_cache/hub/models--sail--Qwen2.5-Math-7B-Oat-Zero/snapshots/9830f56c4b418de8c11cb809d3cc3c483a03afd3
# most important first: does the untrained 7B follow the hints?
for spec in "base7b hints $BASE7" "oatzero7b hints $OZ7" "base7b plain $BASE7" "oatzero7b plain $OZ7"; do
  set -- $spec
  F=$CKPT_EVAL_DIR/${1}_s000_${2}.jsonl
  echo "check7b: sampling $1 $2 $(date)" | tee -a $LOG
  [ -f $F ] || CUDA_VISIBLE_DEVICES=6 VLLM_ENABLE_V1_MULTIPROCESSING=0 python $E gen --model $3 --mode $2 --out $F >> $LOG 2>&1
  if [ -f $F ]; then
    (python $E judge $F >> $LOG 2>&1 && python $E report >> $LOG 2>&1; echo "check7b: judged $1 $2 $(date)" | tee -a $LOG) &
  else
    echo "check7b: sampling FAILED for $1 $2" | tee -a $LOG
  fi
done
wait
echo "check7b: all done $(date)" | tee -a $LOG
