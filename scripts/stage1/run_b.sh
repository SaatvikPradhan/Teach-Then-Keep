#!/usr/bin/env bash
# Stage 1 Plan B: the first H1 run failed because its 4 types were each tied to a topic (10 of 902 training problems
# had two of them), so the token told the model nothing the problem didn't. Plan B uses types that show up together
# on the same problems: direct_computation, brute_force, coordinate_geometry, casework_enumeration (433 contrast
# problems). Same pipeline, outputs with suffix b; reuses the base-none samples and labels. GPUs 0-4.   ~2 h
#   python src/stage1/08_stage1_data.py sft --types direct_computation,brute_force,coordinate_geometry,casework_enumeration \
#       --cap-per-type 1000 --suffix b        (done before this script)
#   tmux new -d -s saatvik-s1b /data/szp6118/Multitudes/scripts/stage1/run_b.sh
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=/data/szp6118/hf_cache VLLM_USE_FLASHINFER_SAMPLER=0
J=out/stage1
H=$J/h1b
mkdir -p $H/gen
exec > >(tee -a $J/run_b.log) 2>&1
log() { echo "== $(date '+%F %T') $*"; }
waitall() { local f=0; for p in "$@"; do wait "$p" || f=1; done; [ $f = 0 ] || { log "FAILED: $STEP"; exit 1; }; }
BASE=/data/szp6118/models/Qwen2.5-Math-1.5B
D=data/stage1
[ -s $D/sft_realb.jsonl ] || { log "FAILED: build sft_realb.jsonl first"; exit 1; }
ln -sf ../../h1/gen/base-none.jsonl $H/gen/base-none.jsonl
ln -sf ../h1/types_base-none.jsonl $H/types_base-none.jsonl

lab() {  # gpu tag shard out
  CUDA_VISIBLE_DEVICES=$1 python src/measure/07_type_judge.py label --gens $H/gen/$2.jsonl --problems $D/math_heldout.jsonl \
    --out $4 --shard $3 > $4.log 2>&1
}

STEP="fine-tune real_b (GPU 0) and shuffled_b (GPU 1); base model told the type in words (GPUs 2-4)"
log "$STEP"
pids=()
for v in real shuffled; do
  g=$([ $v = real ] && echo 0 || echo 1)
  [ -s $J/sft_${v}_b/config.json ] || { CUDA_VISIBLE_DEVICES=$g python src/stage1/09_sft.py --meta $D/sft_typesb.json --data $D/sft_${v}b.jsonl --out $J/sft_${v}_b > $J/sft_${v}_b.log 2>&1 & pids+=($!); }
done
if [ ! -s $H/gen/base-text.jsonl ]; then
  for s in 0 1 2; do
    [ -s $H/gen/base-text-s$s.jsonl ] || CUDA_VISIBLE_DEVICES=$((s + 2)) python src/stage1/10_h1.py gen --suffix b --shard $s/3 --model $BASE --tag base-text --mode text > $H/gen/base-text-s$s.log 2>&1 & pids+=($!)
  done
fi
waitall "${pids[@]}"
[ -s $H/gen/base-text.jsonl ] || cat $H/gen/base-text-s{0,1,2}.jsonl > $H/gen/base-text.jsonl
grep -h "saved" $J/sft_real_b.log $J/sft_shuffled_b.log

STEP="held-out samples from the fine-tuned models (GPUs 0-3); label base-text (GPU 4)"
log "$STEP"
pids=()
for v in real shuffled; do
  g=$([ $v = real ] && echo 0 || echo 2)
  if [ ! -s $H/gen/$v.jsonl ]; then
    for s in 0 1; do
      [ -s $H/gen/$v-s$s.jsonl ] || CUDA_VISIBLE_DEVICES=$((g + s)) python src/stage1/10_h1.py gen --suffix b --shard $s/2 --model $J/sft_${v}_b --tag $v --mode token > $H/gen/$v-s$s.log 2>&1 & pids+=($!)
    done
  fi
done
[ -s $H/types_base-text.jsonl ] || { lab 4 base-text 0/1 $H/types_base-text.jsonl & btpid=$!; }
waitall "${pids[@]}"
for v in real shuffled; do [ -s $H/gen/$v.jsonl ] || cat $H/gen/$v-s{0,1}.jsonl > $H/gen/$v.jsonl; done

STEP="type-label the held-out samples (GPUs 0-3)"
log "$STEP"
pids=()
for v in real shuffled; do
  g=$([ $v = real ] && echo 0 || echo 2)
  if [ ! -s $H/types_$v.jsonl ]; then
    for s in 0 1; do lab $((g + s)) $v $s/2 $H/types_$v-s$s.jsonl & pids+=($!); done
  fi
done
[ -n "$btpid" ] && pids+=($btpid)
waitall "${pids[@]}"
for v in real shuffled; do [ -s $H/types_$v.jsonl ] || cat $H/types_$v-s{0,1}.jsonl > $H/types_$v.jsonl; done

STEP="score"
log "$STEP"
python src/stage1/10_h1.py score --suffix b
log "stage1b done"
