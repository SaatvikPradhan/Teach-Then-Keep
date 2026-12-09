#!/usr/bin/env bash
# Does our local judge code strategies like Beyond Accuracy's coders? GPUs 2,3 by default (one judge split over both):
#   tmux new -d -s saatvik-judge /data/szp6118/Multitudes/scripts/measure/judge_check.sh
#   GPU=2 scripts/measure/judge_check.sh --limit 40     # smoke test on one GPU
# -> out/judge_check/<judge>.txt (agreement, kappa) and <judge>.jsonl (every coding, raw output kept)
set -eo pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=${HF_HOME:-/data/szp6118/hf_cache}
mkdir -p out
[ -s data/processed/gold_coding.jsonl ] || python src/measure/00_prepare.py
CUDA_VISIBLE_DEVICES=${GPU:-2,3} python src/measure/01_judge_check.py "$@" 2>&1 | tee out/judge_check.log
