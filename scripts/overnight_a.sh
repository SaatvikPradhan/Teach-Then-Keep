#!/usr/bin/env bash
# Nov 12 overnight, part A, GPUs 2,3 only: the judge check, then base vs RL generation for two pairs.
#   tmux new -d -s saatvik-overnight /data/szp6118/Multitudes/scripts/overnight_a.sh
# 1. judge check (Qwen3-30B-A3B split over 2,3)                         ~5 min
# 2. Qwen2.5-14B base (GPU 2) vs Qwen-2.5-14B-SimpleRL-Zoo (GPU 3)       ~45-60 min incl. download
# 3. Qwen2.5-Math-1.5B base (GPU 2) vs Oat-Zero (GPU 3), 3072 tokens (4k context)   ~10 min
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=${HF_HOME:-/data/szp6118/hf_cache}
mkdir -p out/generations
exec > >(tee -a out/overnight_a.log) 2>&1

gen() {  # gen <gpu> <model> <tag> [extra args]
  CUDA_VISIBLE_DEVICES=$1 python src/02_generate.py --model "$2" --tag "$3" "${@:4}" > "out/generations/$3.log" 2>&1 \
    || echo "!! $3 failed: see out/generations/$3.log"
}

echo "== $(date)  judge check"
GPU=2,3 scripts/judge_check.sh > /dev/null || echo "!! judge check failed: see out/judge_check.log"
cat out/judge_check/*.txt 2>/dev/null

echo "== $(date)  14B: base vs SimpleRL-Zoo"
gen 2 Qwen/Qwen2.5-14B qwen2.5-14b-base & pids+=($!)
gen 3 hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo qwen2.5-14b-simplerl & pids+=($!)
wait "${pids[@]}"; pids=()  # a bare wait also waits for the tee (bash 5.2) and never returns

echo "== $(date)  1.5B Math: base vs Oat-Zero"
gen 2 /data/szp6118/models/Qwen2.5-Math-1.5B qwen2.5-math-1.5b-base --max-tokens 3072 & pids+=($!)
gen 3 sail/Qwen2.5-Math-1.5B-Oat-Zero qwen2.5-math-1.5b-oatzero --max-tokens 3072 & pids+=($!)
wait "${pids[@]}"; pids=()  # a bare wait also waits for the tee (bash 5.2) and never returns

cat out/generations/*.txt
echo "== $(date)  part A done"
