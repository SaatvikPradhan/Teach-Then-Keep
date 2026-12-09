#!/usr/bin/env bash
# Stage 1 (H1) after generation (stage1_gen.sh) and the type draft (06_types.py both): type-label the samples, build
# the real and shuffled fine-tuning sets, fine-tune both, run the held-out test, score. GPUs 0-4.        ~3-4 h
#   tmux new -d -s saatvik-s1run /data/szp6118/Multitudes/scripts/stage1/run.sh
# Steps skip themselves when their output exists, so it is safe to restart; delete an output to redo that step.
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=/data/szp6118/hf_cache VLLM_USE_FLASHINFER_SAMPLER=0
J=out/stage1
H=$J/h1
mkdir -p $H/gen
exec > >(tee -a $J/run.log) 2>&1
log() { echo "== $(date '+%F %T') $*"; }
wait_for() { until grep -q "$2" "$1" 2>/dev/null; do sleep 30; done; }
waitall() { local f=0; for p in "$@"; do wait "$p" || f=1; done; [ $f = 0 ] || { log "FAILED: $STEP"; exit 1; }; }
BASE=/data/szp6118/models/Qwen2.5-Math-1.5B

log "waiting for generation and the type draft"
wait_for $J/gen.log "stage1 gen done"
wait_for $J/types.log "review.md"

STEP="type-label the training samples"
if [ ! -s $J/types_train.jsonl ]; then
  log "$STEP (GPUs 0-4)"
  pids=()
  for i in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=$i python src/measure/07_type_judge.py label --gens $J/gen/math15-train.jsonl \
      --problems data/stage1/math_train.jsonl --out $J/types_train-s$i.jsonl --shard $i/5 > $J/types_train-s$i.log 2>&1 &
    pids+=($!)
  done
  waitall "${pids[@]}"
  cat $J/types_train-s{0,1,2,3,4}.jsonl > $J/types_train.jsonl
  tail -n 2 $J/types_train-s0.log
fi

STEP="type judge validation on Beyond Accuracy"
vpid=
if [ ! -s $J/type_validate.md ]; then
  log "$STEP (GPU 0, alongside the rest)"
  CUDA_VISIBLE_DEVICES=0 python src/measure/07_type_judge.py validate --n 600 > $J/type_validate.log 2>&1 &
  vpid=$!
fi

STEP="build the fine-tuning sets"
if [ ! -s data/stage1/sft_real.jsonl ]; then
  log "$STEP"
  python src/stage1/08_stage1_data.py sft --m 4 || { log "FAILED: $STEP"; exit 1; }
fi

STEP="fine-tune real (GPU 1) and shuffled (GPU 2); base model samples (GPUs 3, 4)"
log "$STEP"
pids=()
for v in real shuffled; do
  g=$([ $v = real ] && echo 1 || echo 2)
  if [ ! -s $J/sft_$v/config.json ]; then
    CUDA_VISIBLE_DEVICES=$g python src/stage1/09_sft.py --data data/stage1/sft_$v.jsonl --out $J/sft_$v > $J/sft_$v.log 2>&1 &
    pids+=($!)
  fi
done
[ -s $H/gen/base-none.jsonl ] || { CUDA_VISIBLE_DEVICES=3 python src/stage1/10_h1.py gen --model $BASE --tag base-none --mode none > $H/gen/base-none.log 2>&1 & pids+=($!); }
[ -s $H/gen/base-text.jsonl ] || { CUDA_VISIBLE_DEVICES=4 python src/stage1/10_h1.py gen --model $BASE --tag base-text --mode text > $H/gen/base-text.log 2>&1 & pids+=($!); }
waitall "${pids[@]}"
grep -h "step .*/.* loss\|saved" $J/sft_real.log $J/sft_shuffled.log | tail -n 4

STEP="held-out samples from the fine-tuned models (GPUs 1, 2)"
log "$STEP"
pids=()
for v in real shuffled; do
  g=$([ $v = real ] && echo 1 || echo 2)
  [ -s $H/gen/$v.jsonl ] || { CUDA_VISIBLE_DEVICES=$g python src/stage1/10_h1.py gen --model $J/sft_$v --tag $v --mode token > $H/gen/$v.log 2>&1 & pids+=($!); }
done
waitall "${pids[@]}"
[ -n "$vpid" ] && { STEP="type judge validation"; waitall $vpid; cat $J/type_validate.md; }

STEP="type-label the held-out samples (GPUs 0-4)"
log "$STEP"
lab() {  # gpu tag shard out
  CUDA_VISIBLE_DEVICES=$1 python src/measure/07_type_judge.py label --gens $H/gen/$2.jsonl --problems data/stage1/math_heldout.jsonl \
    --out $4 --shard $3 > $4.log 2>&1
}
pids=()
if [ ! -s $H/types_base-none.jsonl ]; then
  lab 3 base-none 0/2 $H/types_base-none-s0.jsonl & pids+=($!)
  lab 4 base-none 1/2 $H/types_base-none-s1.jsonl & pids+=($!)
fi
[ -s $H/types_base-text.jsonl ] || { lab 0 base-text 0/1 $H/types_base-text.jsonl & pids+=($!); }
[ -s $H/types_real.jsonl ] || { lab 1 real 0/1 $H/types_real.jsonl & pids+=($!); }
[ -s $H/types_shuffled.jsonl ] || { lab 2 shuffled 0/1 $H/types_shuffled.jsonl & pids+=($!); }
waitall "${pids[@]}"
[ -s $H/types_base-none.jsonl ] || cat $H/types_base-none-s0.jsonl $H/types_base-none-s1.jsonl > $H/types_base-none.jsonl

STEP="score"
log "$STEP"
python src/stage1/10_h1.py score
log "stage1 done"
