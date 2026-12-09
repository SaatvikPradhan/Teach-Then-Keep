#!/usr/bin/env bash
# Nov 13: Qwen2.5-Math-7B base vs its two released RL models (SimpleRL-Zoo, Oat-Zero) on GPU 4, alongside resume.sh on
# GPU 2. Math-7B has a 4k context, so 3072 tokens.                               ~45 min incl. downloads
#   tmux new -d -s saatvik-gen7b /data/szp6118/Multitudes/scripts/measure/gen7b.sh
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=${HF_HOME:-/data/szp6118/hf_cache}
export CUDA_VISIBLE_DEVICES=${GPU:-4}
mkdir -p out/generations
exec > >(tee -a out/gen7b.log) 2>&1
gen() {  # gen <model> <tag> [extra args]
  echo "== $(date)  generate $2"
  python src/measure/02_generate.py --model "$1" --tag "$2" "${@:3}" > "out/generations/$2.log" 2>&1 \
    || echo "!! $2 failed: see out/generations/$2.log"
  cat "out/generations/$2.txt" 2>/dev/null
}
gen Qwen/Qwen2.5-Math-7B qwen2.5-math-7b-base --max-tokens 3072
gen hkust-nlp/Qwen-2.5-Math-7B-SimpleRL-Zoo qwen2.5-math-7b-simplerl --max-tokens 3072
gen sail/Qwen2.5-Math-7B-Oat-Zero qwen2.5-math-7b-oatzero --max-tokens 3072
echo "== $(date)  7B generation done"
