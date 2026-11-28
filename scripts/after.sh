#!/usr/bin/env bash
# Nov 13, alongside resume.sh: as soon as resume.sh has picked the best judge (step 3), label the three 7B tags with it
# on GPU 4, while resume.sh labels the 14B and 1.5B pairs on GPU 2. Once both are done, relabel any tag that still has
# parse errors or no labels, and recompute the metrics for every pair.             ~45-60 min
#   tmux new -d -s saatvik-after /data/szp6118/Multitudes/scripts/after.sh
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=${HF_HOME:-/data/szp6118/hf_cache}
until grep -q "best judge:" out/resume.log 2>/dev/null && grep -q "7B generation done" out/gen7b.log 2>/dev/null; do sleep 30; done
exec > >(tee -a out/after.log) 2>&1
read -r JUDGE PROMPT < <(python - <<'PY'
import re
m = re.findall(r"best judge: (\S+) / (\S+) ", open("out/resume.log").read())
print(f"/data/szp6118/hf_cache/{m[-1][0]} {m[-1][1]}")
PY
)
label() {  # label <gpus> <log name> <tags...>
  echo "== $(date)  GPU $1: labeling ${*:3} with $(basename "$JUDGE") / $PROMPT"
  CUDA_VISIBLE_DEVICES=$1 python src/03_label.py --judge "$JUDGE" --prompt "$PROMPT" --tags "${@:3}" > "out/labels/$2.log" 2>&1 \
    || echo "!! labeling failed: see out/labels/$2.log"
  grep -E "correct solutions|labeled|condense" "out/labels/$2.log"
}
label 4 after-7b qwen2.5-math-7b-base qwen2.5-math-7b-simplerl qwen2.5-math-7b-oatzero

until grep -q "all done" out/resume.log; do sleep 30; done
tags=($(python - <<'PY'
import json, os
for t in ["qwen2.5-14b-base", "qwen2.5-14b-simplerl", "qwen2.5-math-1.5b-base", "qwen2.5-math-1.5b-oatzero",
          "qwen2.5-math-7b-base", "qwen2.5-math-7b-simplerl", "qwen2.5-math-7b-oatzero"]:
    gen, lab = f"out/generations/{t}.jsonl", f"out/labels/{t}.jsonl"
    if not (os.path.exists(gen) and os.path.getsize(gen)):
        continue
    if not os.path.exists(lab) or any(json.loads(l)["label"] == "parse_error" for l in open(lab)):
        print(t)
PY
))
[ ${#tags[@]} -gt 0 ] && label 2,4 after-redo "${tags[@]}"
python src/04_metrics.py
echo "== $(date)  after done"
