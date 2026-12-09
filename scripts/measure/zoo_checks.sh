#!/usr/bin/env bash
# Nov 13, after zoo.sh and zoo_redo.sh: the grading checks, for every pair.
#   metrics/                     main result: 02's grading (boxed; abel adds SimpleRL-Zoo's text fallbacks)
#   metrics_confirmed/           same, but a solution counts only if the judge's condensed final answer matches the
#                                gold one (abel's last-number fallback passes stray numbers)
#   metrics_lenient/             02b: also accept "the answer is X" without a box (base models given qwen-boxed)
#   metrics_lenient_confirmed/   both
# Only solutions that 02b newly marks correct go to the judge (03 --reuse-dir labels).        ~15-30 min on GPU 2
#   tmux new -d -s saatvik-zoo-checks /data/szp6118/Multitudes/scripts/measure/zoo_checks.sh
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=${HF_HOME:-/data/szp6118/hf_cache}
until grep -q "zoo_redo done" out/zoo_redo.log 2>/dev/null; do sleep 60; done
exec > >(tee -a out/zoo_checks.log) 2>&1
echo "== $(date)  grading checks"
python src/measure/02b_regrade.py
tags=($(ls out/generations/*.jsonl | xargs -n1 basename | sed 's/\.jsonl$//'))
CUDA_VISIBLE_DEVICES=2 python src/measure/03_label.py --judge /data/szp6118/hf_cache/Qwen3.5-27B --prompt paper \
  --gen-dir generations_lenient --label-dir labels_lenient --reuse-dir labels --tags "${tags[@]}" \
  > out/labels/zoo-lenient.log 2>&1 || echo "!! lenient labeling failed: see out/labels/zoo-lenient.log"
grep -E "to judge|nothing to judge|condense" out/labels/zoo-lenient.log
for variant in "metrics" "metrics_confirmed --confirm-answer" \
               "metrics_lenient --gen-dir generations_lenient --label-dir labels_lenient" \
               "metrics_lenient_confirmed --gen-dir generations_lenient --label-dir labels_lenient --confirm-answer"; do
  read -r out extra <<< "$variant"
  python src/measure/04_metrics.py --out-dir $out $extra > "out/$out.log" 2>&1 || echo "!! $out failed: see out/$out.log"
  echo "--- $out: distinct strategies at matched correct count (RL - base)"
  grep -E "^# |^\| rarefied" "out/$out.log" | paste - - | sed -E 's/^# //; s/\| rarefied \|//'
done
echo "== $(date)  checks done"
