#!/usr/bin/env bash
# Nov 14: 128 samples per problem for every base/RL pair (roadmap t28: more problems with enough correct solutions on
# both sides to compare, so tighter intervals). The 32 samples in out/generations stay; each model gets 96 more with
# another seed (--seed 1), numbered 32-127, in out/generations_x96, labeled into out/labels_x96, with the same prompt
# and token cap as its 32-sample run. Once zoo_redo.sh has finished the 32-sample files, the two are merged into
# out/generations128 and out/labels128, and 04_metrics writes out/metrics128 and out/metrics128_confirmed.
#
# GPUs 5,6 (tensor parallel: the 24B/32B models, then anything) and 7 from the start; GPUs 3,4 and 2 join once
# zoo_checks.sh is done. Workers pull jobs from the queues in out/s128/ (most important first; the looping Mistral-7B
# RL last) and label in batches, one judge load each, once 2,000+ correct solutions are waiting or no generation they
# can run is left. Safe to restart: queues and done/failed markers persist.                       ~10-12 h
#   tmux new -d -s saatvik-s128 /data/szp6118/Multitudes/scripts/measure/s128.sh
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=${HF_HOME:-/data/szp6118/hf_cache} VLLM_USE_FLASHINFER_SAMPLER=0
Q=out/s128
mkdir -p $Q/done $Q/failed out/generations_x96 out/labels_x96
exec > >(tee -a $Q/s128.log) 2>&1
JUDGE=/data/szp6118/hf_cache/Qwen3.5-27B
TOK=$PWD/out/tokenizers
echo "== $(date)  s128 start"

# tag  model  template  extra args, as in the 32-sample run
BIG="mistral-24b-simplerl hkust-nlp/Mistral-Small-24B-SimpleRL-Zoo qwen-boxed
qwen2.5-32b-simplerl hkust-nlp/Qwen-2.5-32B-SimpleRL-Zoo qwen-boxed
qwen2.5-32b-base Qwen/Qwen2.5-32B qwen-boxed"
SMALL="qwen2.5-14b-base Qwen/Qwen2.5-14B qwen-boxed
qwen2.5-14b-simplerl hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo qwen-boxed
qwen2.5-math-7b-base Qwen/Qwen2.5-Math-7B qwen-boxed --max-tokens 3072
qwen2.5-math-7b-simplerl hkust-nlp/Qwen-2.5-Math-7B-SimpleRL-Zoo qwen-boxed --max-tokens 3072
qwen2.5-math-7b-oatzero sail/Qwen2.5-Math-7B-Oat-Zero qwen-boxed --max-tokens 3072
qwen2.5-math-1.5b-base /data/szp6118/models/Qwen2.5-Math-1.5B qwen-boxed --max-tokens 3072
qwen2.5-math-1.5b-oatzero sail/Qwen2.5-Math-1.5B-Oat-Zero qwen-boxed --max-tokens 3072
qwen2.5-7b-base Qwen/Qwen2.5-7B qwen-boxed
qwen2.5-7b-simplerl hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo qwen-boxed
qwen2.5-1.5b-base Qwen/Qwen2.5-1.5B abel
qwen2.5-1.5b-simplerl hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo abel
qwen2.5-0.5b-base Qwen/Qwen2.5-0.5B abel
qwen2.5-0.5b-simplerl hkust-nlp/Qwen-2.5-0.5B-SimpleRL-Zoo abel
llama3.1-8b-base unsloth/Meta-Llama-3.1-8B abel
llama3.1-8b-simplerl hkust-nlp/Llama-3.1-8B-SimpleRL-Zoo abel
deepseek-math-7b-base deepseek-ai/deepseek-math-7b-base qwen-boxed --max-tokens 3072 --tokenizer $TOK/deepseek-math-7b-base
deepseek-math-7b-simplerl hkust-nlp/DeepSeek-Math-7B-SimpleRL-Zoo qwen-boxed --max-tokens 3072 --tokenizer $TOK/deepseek-math-7b-simplerl
mistral-24b-base mistralai/Mistral-Small-24B-Base-2501 qwen-boxed
mistral-7b-base mistralai/Mistral-7B-v0.1 abel --max-tokens 4096
mistral-7b-simplerl hkust-nlp/Mistral-7B-v0.1-SimpleRL-Zoo abel --max-tokens 4096"
[ -f $Q/small.q ] || { echo "$BIG" > $Q/big.q; echo "$SMALL" > $Q/small.q; : > $Q/label.q; }
ALL=$(printf "%s\n%s\n" "$BIG" "$SMALL" | awk '{print $1}')

pop() {  # pop <queue>: print and remove its first line
  ( flock 9; head -n1 "$1"; sed -i '1d' "$1" ) 9>"$Q/lock"
}
push_label() { ( flock 9; echo "$1 ${2:-0}" >> $Q/label.q ) 9>"$Q/lock"; }
take_labels() {  # take_labels <min>: take every waiting label job if their correct solutions add up to <min>
  ( flock 9
    if [ -s $Q/label.q ] && [ "$(awk '{s += $2} END {print s + 0}' $Q/label.q)" -ge "$1" ]; then
      awk '{print $1}' $Q/label.q; : > $Q/label.q
    fi ) 9>"$Q/lock"
}
gens_left() { [ -s $Q/small.q ] || { [ "$1" = pair ] && [ -s $Q/big.q ]; }; }
all_done() { for t in $ALL; do [ -e $Q/done/$t ] || [ -e $Q/failed/$t ] || return 1; done; }

run_gen() {  # run_gen <gpus> <tag> <model> <template> [extra args]
  local gpus=$1 tag=$2 model=$3 template=$4; shift 4
  echo "== $(date +%T)  GPU $gpus: generate $tag x96 ($template $*)"
  if CUDA_VISIBLE_DEVICES=$gpus python src/measure/02_generate.py --model "$model" --tag "$tag" --template "$template" "$@" \
       --n 96 --seed 1 --sample-offset 32 --gen-dir generations_x96 > out/generations_x96/$tag.log 2>&1; then
    grep -E "^all|truncated" out/generations_x96/$tag.txt | sed "s/^/   $tag: /"
    push_label "$tag" "$(grep -oP 'correct solutions to label: \K\d+' out/generations_x96/$tag.txt)"
  else
    echo "!! $tag generation failed: see out/generations_x96/$tag.log"; touch $Q/failed/$tag
  fi
}
run_label() {  # run_label <gpus> <tags...>
  local gpus=$1; shift
  local log=out/labels_x96/s128-$(date +%H%M)-gpu${gpus/,/}.log
  echo "== $(date +%T)  GPU $gpus: label $*"
  if CUDA_VISIBLE_DEVICES=$gpus python src/measure/03_label.py --judge $JUDGE --prompt paper --gen-dir generations_x96 \
       --label-dir labels_x96 --tags "$@" > $log 2>&1; then
    grep -E "labeled|condense" $log | sed "s/^/   /"
    for t in "$@"; do touch $Q/done/$t; done
  else
    echo "!! labeling failed: see $log"; for t in "$@"; do touch $Q/failed/$t; done
  fi
}
worker() {  # worker <gpus> <pair|single>
  local gpus=$1 kind=$2 min tags job
  echo "== $(date +%T)  worker on GPU $gpus ($kind) starts"
  until all_done; do
    if gens_left $kind; then min=2000; else min=0; fi
    tags=$(take_labels $min)
    if [ -n "$tags" ]; then run_label $gpus $tags; continue; fi
    job=""; [ $kind = pair ] && job=$(pop $Q/big.q); [ -z "$job" ] && job=$(pop $Q/small.q)
    if [ -n "$job" ]; then run_gen $gpus $job; continue; fi
    sleep 60  # another worker is still generating
  done
  echo "== $(date +%T)  worker on GPU $gpus done"
}
late() {  # GPUs 3,4 and 2 join once the 32-sample run and its checks are done
  until grep -q "checks done" out/zoo_checks.log 2>/dev/null; do all_done && return; sleep 60; done
  worker 3,4 pair & local a=$!
  worker 2 single & local b=$!
  wait $a $b
}

worker 5,6 pair & w1=$!
worker 7 single & w2=$!
late & w3=$!
wait $w1 $w2 $w3  # a bare wait also waits for the tee (bash 5.2) and never returns
ls $Q/failed | sed "s/^/!! failed: /"

until grep -q "zoo_redo done" out/zoo_redo.log 2>/dev/null; do sleep 60; done
echo "== $(date)  merging the 32 and 96 samples"
python - <<'PY'
import sys
sys.path.insert(0, "src")
from common import OUT, read_jsonl, write_jsonl
for d32, d96, d128 in [("generations", "generations_x96", "generations128"), ("labels", "labels_x96", "labels128")]:
    for f in sorted((OUT / d96).glob("*.jsonl")):
        if not (OUT / d32 / f.name).exists():
            print(f"   {d128}: no 32-sample file for {f.stem}, skipped")
            continue
        write_jsonl(OUT / d128 / f.name, read_jsonl(OUT / d32 / f.name) + read_jsonl(f))
    print(f"   {d128}: {len(list((OUT / d128).glob('*.jsonl')))} files")
PY
for variant in "metrics128" "metrics128_confirmed --confirm-answer"; do
  read -r out extra <<< "$variant"
  python src/measure/04_metrics.py --gen-dir generations128 --label-dir labels128 --out-dir $out $extra > out/$out.log 2>&1 \
    || echo "!! $out failed: see out/$out.log"
  echo "--- $out: distinct strategies at matched correct count (RL - base)"
  grep -E "^# |^\| rarefied" out/$out.log | paste - - | sed -E 's/^# //; s/\| rarefied \|//'
done
echo "== $(date)  s128 done"
