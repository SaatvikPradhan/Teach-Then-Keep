#!/usr/bin/env bash
# Stage 1 Plan C: runs 1 and B started all 4 new tokens at the same mean embedding, so they stayed identical (0.005
# apart; ordinary tokens are ~1.7 apart) and the model could not tell them apart. Plan C: same data and types as B
# (direct_computation, brute_force, coordinate_geometry, casework_enumeration), but each token starts at a distinct
# random point and its row trains at lr 1e-3 (09_sft.py --init random --new-lr 1e-3). Reuses B's base-model samples
# and labels. Quick likelihood check (11_token_check.py) right after fine-tuning. GPUs 0-4.           ~1.5 h
#   tmux new -d -s saatvik-s1c /data/szp6118/Multitudes/scripts/stage1/run_c.sh
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=/data/szp6118/hf_cache VLLM_USE_FLASHINFER_SAMPLER=0
J=out/stage1
H=$J/h1c
D=data/stage1
mkdir -p $H/gen
exec > >(tee -a $J/run_c.log) 2>&1
log() { echo "== $(date '+%F %T') $*"; }
waitall() { local f=0; for p in "$@"; do wait "$p" || f=1; done; [ $f = 0 ] || { log "FAILED: $STEP"; exit 1; }; }
for f in gen/base-none.jsonl gen/base-text.jsonl types_base-none.jsonl types_base-text.jsonl; do
  ln -sf "$(readlink -f $J/h1b/$f)" $H/$f
done
lab() {  # gpu tag shard out
  CUDA_VISIBLE_DEVICES=$1 python src/measure/07_type_judge.py label --gens $H/gen/$2.jsonl --problems $D/math_heldout.jsonl \
    --out $4 --shard $3 > $4.log 2>&1
}
# real: 3 shards on GPUs 0,1,2; shuffled: 2 shards on GPUs 3,4
gpus() { [ $1 = real ] && echo "0 1 2" || echo "3 4"; }

STEP="fine-tune real_c (GPU 0) and shuffled_c (GPU 1)"
log "$STEP"
pids=()
for v in real shuffled; do
  g=$([ $v = real ] && echo 0 || echo 1)
  [ -s $J/sft_${v}_c/config.json ] || { CUDA_VISIBLE_DEVICES=$g python src/stage1/09_sft.py --init random --new-lr 1e-3 \
    --meta $D/sft_typesc.json --data $D/sft_${v}b.jsonl --out $J/sft_${v}_c > $J/sft_${v}_c.log 2>&1 & pids+=($!); }
done
waitall "${pids[@]}"
grep -h "saved\|pairwise" $J/sft_real_c.log | tail -2

STEP="likelihood check (GPUs 0, 1)"
log "$STEP"
pids=()
for v in real shuffled; do
  g=$([ $v = real ] && echo 0 || echo 1)
  [ -s $J/tokcheck_${v}_c.md ] || { CUDA_VISIBLE_DEVICES=$g python src/stage1/11_token_check.py --model $J/sft_${v}_c \
    --meta $D/sft_typesc.json --out $J/tokcheck_${v}_c.md > $J/tokcheck_${v}_c.log 2>&1 & pids+=($!); }
done
waitall "${pids[@]}"
cat $J/tokcheck_real_c.md $J/tokcheck_shuffled_c.md

STEP="held-out samples from the fine-tuned models (GPUs 0-4)"
log "$STEP"
pids=()
for v in real shuffled; do
  gs=($(gpus $v)); n=${#gs[@]}
  if [ ! -s $H/gen/$v.jsonl ]; then
    for s in $(seq 0 $((n - 1))); do
      [ -s $H/gen/$v-s$s.jsonl ] || { CUDA_VISIBLE_DEVICES=${gs[$s]} python src/stage1/10_h1.py gen --suffix c --shard $s/$n \
        --model $J/sft_${v}_c --tag $v --mode token > $H/gen/$v-s$s.log 2>&1 & pids+=($!); }
    done
  fi
done
waitall "${pids[@]}"
for v in real shuffled; do
  gs=($(gpus $v)); n=${#gs[@]}
  [ -s $H/gen/$v.jsonl ] || cat $(for s in $(seq 0 $((n - 1))); do echo $H/gen/$v-s$s.jsonl; done) > $H/gen/$v.jsonl
done

STEP="type-label the held-out samples (GPUs 0-4)"
log "$STEP"
pids=()
for v in real shuffled; do
  gs=($(gpus $v)); n=${#gs[@]}
  if [ ! -s $H/types_$v.jsonl ]; then
    for s in $(seq 0 $((n - 1))); do
      [ -s $H/types_$v-s$s.jsonl ] || { lab ${gs[$s]} $v $s/$n $H/types_$v-s$s.jsonl & pids+=($!); }
    done
  fi
done
waitall "${pids[@]}"
for v in real shuffled; do
  gs=($(gpus $v)); n=${#gs[@]}
  [ -s $H/types_$v.jsonl ] || cat $(for s in $(seq 0 $((n - 1))); do echo $H/types_$v-s$s.jsonl; done) > $H/types_$v.jsonl
done

STEP="score"
log "$STEP"
python src/stage1/10_h1.py score --suffix c && log "stage1c done" || log "FAILED: $STEP"
