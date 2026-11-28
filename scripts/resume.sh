#!/usr/bin/env bash
# Nov 13: finishes the overnight run on GPU 2 alone. Another user's training has held GPU 3 since ~07:30, and part A
# hung right after the 14B pair: a bare `wait` in bash 5.2 also waits for the log's tee, which never exits.
#   tmux new -d -s saatvik-resume /data/szp6118/Multitudes/scripts/resume.sh
# 1. label the 14B pair with last night's judge (Qwen3-30B-A3B / paper), metrics    ~20-30 min
#    kept as out/labels_q30-paper and out/metrics_q30-paper
# 2. Qwen2.5-Math-1.5B base, then Oat-Zero, 3072 tokens                             ~15 min
# 3. judge checks: Qwen3-30B-A3B reason + strict, Qwen3.5-27B paper + reason        ~60 min
# 4. label with the best judge by kappa (all four tags; only the 1.5B pair if last night's judge stays best), metrics
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=${HF_HOME:-/data/szp6118/hf_cache}
export CUDA_VISIBLE_DEVICES=${GPU:-2}
mkdir -p out/labels out/generations out/judge_check
exec > >(tee -a out/resume.log) 2>&1
Q30=/data/szp6118/hf_cache/Qwen3-30B-A3B-Instruct-2507
Q35=/data/szp6118/hf_cache/Qwen3.5-27B
B14=(qwen2.5-14b-base qwen2.5-14b-simplerl)
M15=(qwen2.5-math-1.5b-base qwen2.5-math-1.5b-oatzero)

label() {  # label <judge> <prompt> <log name> <tags...>
  echo "== $(date)  labeling ${*:4} with $(basename "$1") / $2"
  python src/03_label.py --judge "$1" --prompt "$2" --tags "${@:4}" > "out/labels/$3.log" 2>&1 \
    || echo "!! labeling failed: see out/labels/$3.log"
  grep -E "correct solutions|labeled|condense" "out/labels/$3.log"
}
gen() {  # gen <model> <tag> [extra args]
  echo "== $(date)  generate $2"
  python src/02_generate.py --model "$1" --tag "$2" "${@:3}" > "out/generations/$2.log" 2>&1 \
    || echo "!! $2 failed: see out/generations/$2.log"
  cat "out/generations/$2.txt" 2>/dev/null
}
check() {  # check <judge> <prompt>
  local name; name="$(basename "$1")-$2"
  echo "== $(date)  judge check $name"
  python src/01_judge_check.py --judge "$1" --prompt "$2" > "out/judge_check/$name.log" 2>&1 \
    || echo "!! judge check $name failed: see out/judge_check/$name.log"
  grep -E "^all|novel" "out/judge_check/$name.txt" 2>/dev/null
}

label $Q30 paper prelim-q30-paper "${B14[@]}"
python src/04_metrics.py
rm -rf out/labels_q30-paper out/metrics_q30-paper
cp -r out/labels out/labels_q30-paper && cp -r out/metrics out/metrics_q30-paper
echo "== $(date)  step 1 done (14B labels + metrics with Qwen3-30B / paper)"

gen /data/szp6118/models/Qwen2.5-Math-1.5B qwen2.5-math-1.5b-base --max-tokens 3072
gen sail/Qwen2.5-Math-1.5B-Oat-Zero qwen2.5-math-1.5b-oatzero --max-tokens 3072
echo "== $(date)  step 2 done (1.5B generations)"

check $Q30 reason
check $Q30 strict
check $Q35 paper
check $Q35 reason
echo "== $(date)  step 3 done (judge checks)"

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
if [ "$(basename "$JUDGE")-$PROMPT" = "$(basename $Q30)-paper" ]; then want=("${M15[@]}"); else want=("${B14[@]}" "${M15[@]}"); fi
tags=()
for t in "${want[@]}"; do [ -s "out/generations/$t.jsonl" ] && tags+=("$t"); done
label "$JUDGE" "$PROMPT" "final-$(basename "$JUDGE")-$PROMPT" "${tags[@]}"
python src/04_metrics.py
echo "== $(date)  all done"
