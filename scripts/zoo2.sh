#!/usr/bin/env bash
# Nov 14, 1:30 AM: replaces the rest of zoo.sh, which was stopped while running Mistral-7B RL (GPU 2) and Mistral-24B RL
# (GPU 4), with GPU 3 sitting idle until the 32B step.
#   - Mistral-7B RL loops on every answer until the token cap (smoke test: 32/32 truncated at 8,192, the same line
#     repeated), so its run would have taken ~6 h to produce loops. The Mistral-7B pair is rerun with a 4,096 cap, base
#     and RL alike; the 8,192 base run is kept in out/generations/max8192/.
#   - Mistral-24B RL reasons for real but at length (smoke test: median 4,280 tokens, 28% truncated), and one GPU holds
#     only ~18 such answers at once (~5 h left). It is restarted with tensor parallelism on GPUs 3,4, then the 32B pair.
# Same settings as zoo.sh otherwise. Writes "zoo done" to out/zoo.log at the end, so zoo_redo.sh and zoo_checks.sh,
# which wait for it, carry on.                                                                           ~4.5-5 h
#   tmux new -d -s saatvik-zoo2 /data/szp6118/Multitudes/scripts/zoo2.sh
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=${HF_HOME:-/data/szp6118/hf_cache}
exec > >(tee -a out/zoo.log) 2>&1
JUDGE=/data/szp6118/hf_cache/Qwen3.5-27B
echo "== $(date)  zoo2 start (zoo.sh stopped; see scripts/zoo2.sh)"

gen() {  # gen <gpus> <model> <tag> <template> [extra args]
  echo "== $(date +%T)  GPU $1: generate $3 ($4 ${*:5})"
  CUDA_VISIBLE_DEVICES=$1 python src/02_generate.py --model "$2" --tag "$3" --template "$4" "${@:5}" \
    > "out/generations/$3.log" 2>&1 || echo "!! $3 failed: see out/generations/$3.log"
  grep -E "^all|truncated" "out/generations/$3.txt" 2>/dev/null | sed "s/^/   $3: /"
}
label() {  # label <gpus> <log name> <tags...>
  echo "== $(date +%T)  GPU $1: label ${*:3}"
  CUDA_VISIBLE_DEVICES=$1 python src/03_label.py --judge "$JUDGE" --prompt paper --tags "${@:3}" \
    > "out/labels/$2.log" 2>&1 || echo "!! labeling failed: see out/labels/$2.log"
  grep -E "labeled|condense" "out/labels/$2.log" | sed "s/^/   /"
}

q2() {  # GPU 2: the small Qwens, the Mistral-7B pair at 4,096, then label everything generated so far
  gen 2 Qwen/Qwen2.5-0.5B qwen2.5-0.5b-base abel;   gen 2 hkust-nlp/Qwen-2.5-0.5B-SimpleRL-Zoo qwen2.5-0.5b-simplerl abel
  gen 2 Qwen/Qwen2.5-1.5B qwen2.5-1.5b-base abel;   gen 2 hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo qwen2.5-1.5b-simplerl abel
  gen 2 mistralai/Mistral-7B-v0.1 mistral-7b-base abel --max-tokens 4096
  gen 2 hkust-nlp/Mistral-7B-v0.1-SimpleRL-Zoo mistral-7b-simplerl abel --max-tokens 4096
  label 2 zoo-gpu2 llama3.1-8b-base llama3.1-8b-simplerl mistral-7b-base mistral-7b-simplerl \
    qwen2.5-0.5b-base qwen2.5-0.5b-simplerl qwen2.5-1.5b-base qwen2.5-1.5b-simplerl \
    deepseek-math-7b-base deepseek-math-7b-simplerl qwen2.5-7b-base qwen2.5-7b-simplerl mistral-24b-base
}
q34() {  # GPUs 3,4: Mistral-24B RL and the 32B pair, tensor parallel, then label them
  gen 3,4 hkust-nlp/Mistral-Small-24B-SimpleRL-Zoo mistral-24b-simplerl qwen-boxed
  gen 3,4 Qwen/Qwen2.5-32B qwen2.5-32b-base qwen-boxed
  gen 3,4 hkust-nlp/Qwen-2.5-32B-SimpleRL-Zoo qwen2.5-32b-simplerl qwen-boxed
  label 3,4 zoo-gpu34 mistral-24b-simplerl qwen2.5-32b-base qwen2.5-32b-simplerl
}

q2 & p2=$!
q34 & p34=$!
wait "$p2" "$p34"  # a bare wait also waits for the tee (bash 5.2) and never returns
python src/04_metrics.py > out/zoo_metrics.log 2>&1 || echo "!! metrics failed: see out/zoo_metrics.log"
grep -E "^# |^\| rarefied|^\| top_share|^\| pass@1 |Correct solutions|novel' share" out/zoo_metrics.log
echo "== $(date)  zoo done"
