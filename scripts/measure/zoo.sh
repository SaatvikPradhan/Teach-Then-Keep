#!/usr/bin/env bash
# Nov 13: the base vs RL collapse test on the rest of SimpleRL-Zoo's released models (4 non-Qwen pairs, 4 more Qwen
# sizes), 32 samples each, on GPUs 2, 3, 4. Each pair gets the prompt its RL model was trained with (02_generate.py).
#   GPU 2   Llama-3.1-8B, Mistral-7B, Qwen2.5-0.5B, Qwen2.5-1.5B (abel), then labels them
#   GPU 3   DeepSeek-Math-7B (4k context, 3072 tokens), Qwen2.5-7B (qwen-boxed)
#   GPU 4   Mistral-Small-24B (qwen-boxed)
#   GPU 3,4 then Qwen2.5-32B (qwen-boxed, tensor parallel), then label everything from GPUs 3 and 4
# Downloads (~500 GB: SimpleRL-Zoo saved its RL models in fp32) run ahead in the background. Llama-3.1-8B is gated
# and there is no HF token here, so the base comes from unsloth's ungated copy of the same weights.   ~6-7 h
#   tmux new -d -s saatvik-zoo /data/szp6118/Multitudes/scripts/measure/zoo.sh
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=${HF_HOME:-/data/szp6118/hf_cache}
mkdir -p out/generations out/labels
exec > >(tee -a out/zoo.log) 2>&1
JUDGE=/data/szp6118/hf_cache/Qwen3.5-27B
echo "== $(date)  zoo start"

fetch() {  # fetch <hf ids...>: download in order, so each queue finds its next model on disk
  for m in "$@"; do
    hf download "$m" --exclude "*.pth" --exclude "original/*" > /dev/null 2>&1 && echo "   $(date +%T) downloaded $m" \
      || echo "!! download failed: $m"
  done
}
gen() {  # gen <gpus> <model> <tag> <template> [extra args]
  echo "== $(date +%T)  GPU $1: generate $3 ($4)"
  CUDA_VISIBLE_DEVICES=$1 python src/measure/02_generate.py --model "$2" --tag "$3" --template "$4" "${@:5}" \
    > "out/generations/$3.log" 2>&1 || echo "!! $3 failed: see out/generations/$3.log"
  grep -E "^all|truncated" "out/generations/$3.txt" 2>/dev/null | sed "s/^/   $3: /"
}
label() {  # label <gpus> <log name> <tags...>
  echo "== $(date +%T)  GPU $1: label ${*:3}"
  CUDA_VISIBLE_DEVICES=$1 python src/measure/03_label.py --judge "$JUDGE" --prompt paper --tags "${@:3}" \
    > "out/labels/$2.log" 2>&1 || echo "!! labeling failed: see out/labels/$2.log"
  grep -E "labeled|condense" "out/labels/$2.log" | sed "s/^/   /"
}

LLAMA=(unsloth/Meta-Llama-3.1-8B hkust-nlp/Llama-3.1-8B-SimpleRL-Zoo)
MIS7=(mistralai/Mistral-7B-v0.1 hkust-nlp/Mistral-7B-v0.1-SimpleRL-Zoo)
Q05=(Qwen/Qwen2.5-0.5B hkust-nlp/Qwen-2.5-0.5B-SimpleRL-Zoo)
Q15=(Qwen/Qwen2.5-1.5B hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo)
DSM=(deepseek-ai/deepseek-math-7b-base hkust-nlp/DeepSeek-Math-7B-SimpleRL-Zoo)
Q7=(Qwen/Qwen2.5-7B hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo)
MIS24=(mistralai/Mistral-Small-24B-Base-2501 hkust-nlp/Mistral-Small-24B-SimpleRL-Zoo)
Q32=(Qwen/Qwen2.5-32B hkust-nlp/Qwen-2.5-32B-SimpleRL-Zoo)

fetch "${LLAMA[@]}" "${MIS7[@]}" "${Q05[@]}" "${Q15[@]}" & dl=($!)
fetch "${DSM[@]}" "${Q7[@]}" "${Q32[@]}" & dl+=($!)
fetch "${MIS24[@]}" & dl+=($!)

q1() {
  gen 2 "${LLAMA[0]}" llama3.1-8b-base abel;   gen 2 "${LLAMA[1]}" llama3.1-8b-simplerl abel
  gen 2 "${MIS7[0]}" mistral-7b-base abel;     gen 2 "${MIS7[1]}" mistral-7b-simplerl abel
  gen 2 "${Q05[0]}" qwen2.5-0.5b-base abel;    gen 2 "${Q05[1]}" qwen2.5-0.5b-simplerl abel
  gen 2 "${Q15[0]}" qwen2.5-1.5b-base abel;    gen 2 "${Q15[1]}" qwen2.5-1.5b-simplerl abel
  label 2 zoo-gpu2 llama3.1-8b-base llama3.1-8b-simplerl mistral-7b-base mistral-7b-simplerl \
    qwen2.5-0.5b-base qwen2.5-0.5b-simplerl qwen2.5-1.5b-base qwen2.5-1.5b-simplerl
}
q2() {
  gen 3 "${DSM[0]}" deepseek-math-7b-base qwen-boxed --max-tokens 3072
  gen 3 "${DSM[1]}" deepseek-math-7b-simplerl qwen-boxed --max-tokens 3072
  gen 3 "${Q7[0]}" qwen2.5-7b-base qwen-boxed; gen 3 "${Q7[1]}" qwen2.5-7b-simplerl qwen-boxed
}
q3() {
  gen 4 "${MIS24[0]}" mistral-24b-base qwen-boxed; gen 4 "${MIS24[1]}" mistral-24b-simplerl qwen-boxed
}

q1 & p1=$!
q2 & p2=$!
q3 & p3=$!
wait "$p2" "$p3"  # a bare wait also waits for the tee (bash 5.2) and never returns
gen 3,4 "${Q32[0]}" qwen2.5-32b-base qwen-boxed; gen 3,4 "${Q32[1]}" qwen2.5-32b-simplerl qwen-boxed
label 3 zoo-gpu3 deepseek-math-7b-base deepseek-math-7b-simplerl qwen2.5-7b-base qwen2.5-7b-simplerl & p4=$!
label 4 zoo-gpu4 mistral-24b-base mistral-24b-simplerl qwen2.5-32b-base qwen2.5-32b-simplerl & p5=$!
wait "$p1" "$p4" "$p5" "${dl[@]}"
python src/measure/04_metrics.py > out/zoo_metrics.log 2>&1 || echo "!! metrics failed: see out/zoo_metrics.log"
grep -E "^# |^\| rarefied|^\| top_share|^\| pass@1 |Correct solutions|novel' share" out/zoo_metrics.log
echo "== $(date)  zoo done"
