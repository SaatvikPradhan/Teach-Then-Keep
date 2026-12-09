#!/usr/bin/env bash
# Base vs RL, one model per GPU, both at once (32 samples per problem, same prompt):
#   tmux new -d -s saatvik-gen /data/szp6118/Multitudes/scripts/measure/generate.sh
# GPU 2  Qwen/Qwen2.5-14B                       -> out/generations/qwen2.5-14b-base.{jsonl,txt}
# GPU 3  hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo    -> out/generations/qwen2.5-14b-simplerl.{jsonl,txt}
# The first run downloads both models (~90 GB) into HF_HOME.
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=${HF_HOME:-/data/szp6118/hf_cache}
mkdir -p out/generations
[ -s data/processed/problems.jsonl ] || python src/measure/00_prepare.py

CUDA_VISIBLE_DEVICES=2 python src/measure/02_generate.py --model Qwen/Qwen2.5-14B --tag qwen2.5-14b-base "$@" \
  > out/generations/qwen2.5-14b-base.log 2>&1 &
p1=$!
CUDA_VISIBLE_DEVICES=3 python src/measure/02_generate.py --model hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo --tag qwen2.5-14b-simplerl "$@" \
  > out/generations/qwen2.5-14b-simplerl.log 2>&1 &
p2=$!
fail=0
wait $p1 || fail=1
wait $p2 || fail=1
cat out/generations/qwen2.5-14b-base.txt out/generations/qwen2.5-14b-simplerl.txt 2>/dev/null
[ "$fail" = 0 ] || echo "!! a run failed: see out/generations/*.log"
