#!/usr/bin/env bash
# Nov 12 overnight, part B, GPUs 2,3, after part A: try two more judges, keep the one that agrees best with the
# gold labels (kappa over all rows), label every correct solution with it, and compute the metrics.
#   started by scripts/overnight.sh once part A has finished
# 1. judge check: Qwen3-30B-A3B with the reason and strict prompts; Qwen3.5-27B with paper and reason   ~25 min
# 2. 03_label with the best judge on every generation that exists                                          ~20-40 min
# 3. 04_metrics (CPU)
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=${HF_HOME:-/data/szp6118/hf_cache}
exec > >(tee -a out/overnight_b.log) 2>&1
export CUDA_VISIBLE_DEVICES=2,3
Q30=/data/szp6118/hf_cache/Qwen3-30B-A3B-Instruct-2507
Q35=/data/szp6118/hf_cache/Qwen3.5-27B

check() {  # check <judge> <prompt>
  echo "== $(date)  judge check $(basename "$1") / $2"
  python src/01_judge_check.py --judge "$1" --prompt "$2" > "out/judge_check/$(basename "$1")-$2.log" 2>&1 \
    || echo "!! judge check $(basename "$1") / $2 failed: see out/judge_check/$(basename "$1")-$2.log"
}
check $Q30 reason
check $Q30 strict
check $Q35 paper
check $Q35 reason
cat out/judge_check/*.txt

best=$(python - <<'EOF'
import glob, re
best = None
for f in glob.glob("out/judge_check/*.txt"):
    m = re.search(r"^all\s+n=\s*\d+\s+agreement [\d.]+\s+kappa ([\d.-]+)", open(f).read(), re.M)
    if m and (best is None or float(m.group(1)) > best[0]):
        best = (float(m.group(1)), f)
name = best[1].split("/")[-1][:-4]
judge, prompt = name.rsplit("-", 1)
print(f"/data/szp6118/hf_cache/{judge} {prompt} {best[0]}")
EOF
)
read -r JUDGE PROMPT KAPPA <<< "$best"
echo "== $(date)  best judge: $(basename "$JUDGE") / $PROMPT (kappa $KAPPA)"

tags=()
for t in qwen2.5-14b-base qwen2.5-14b-simplerl qwen2.5-math-1.5b-base qwen2.5-math-1.5b-oatzero; do
  [ -s "out/generations/$t.jsonl" ] && tags+=("$t")
done
echo "== $(date)  labeling ${tags[*]}"
python src/03_label.py --judge "$JUDGE" --prompt "$PROMPT" --tags "${tags[@]}" > out/labels.log 2>&1 \
  || echo "!! labeling failed: see out/labels.log"
grep -E "correct solutions|labeled|condense" out/labels.log

echo "== $(date)  metrics"
python src/04_metrics.py
echo "== $(date)  part B done"
