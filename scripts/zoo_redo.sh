#!/usr/bin/env bash
# Nov 13, alongside zoo.sh: a ~1 min DNS outage at 22:21 made zoo.sh's prefetch give up on 7 models. This script
# (1) downloads every zoo model with retries, so zoo.sh's queues find them on disk, then (2) once zoo.sh is done,
# reruns any generation or labeling that failed and recomputes the metrics.
#   tmux new -d -s saatvik-zoo-redo /data/szp6118/Multitudes/scripts/zoo_redo.sh
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=${HF_HOME:-/data/szp6118/hf_cache}
exec > >(tee -a out/zoo_redo.log) 2>&1
JUDGE=/data/szp6118/hf_cache/Qwen3.5-27B

# tag  model  template  extra args, in zoo.sh's queue order
SPECS="llama3.1-8b-base unsloth/Meta-Llama-3.1-8B abel
llama3.1-8b-simplerl hkust-nlp/Llama-3.1-8B-SimpleRL-Zoo abel
mistral-7b-base mistralai/Mistral-7B-v0.1 abel
mistral-7b-simplerl hkust-nlp/Mistral-7B-v0.1-SimpleRL-Zoo abel
qwen2.5-0.5b-base Qwen/Qwen2.5-0.5B abel
qwen2.5-0.5b-simplerl hkust-nlp/Qwen-2.5-0.5B-SimpleRL-Zoo abel
qwen2.5-1.5b-base Qwen/Qwen2.5-1.5B abel
qwen2.5-1.5b-simplerl hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo abel
deepseek-math-7b-base deepseek-ai/deepseek-math-7b-base qwen-boxed --max-tokens 3072
deepseek-math-7b-simplerl hkust-nlp/DeepSeek-Math-7B-SimpleRL-Zoo qwen-boxed --max-tokens 3072
qwen2.5-7b-base Qwen/Qwen2.5-7B qwen-boxed
qwen2.5-7b-simplerl hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo qwen-boxed
mistral-24b-base mistralai/Mistral-Small-24B-Base-2501 qwen-boxed
mistral-24b-simplerl hkust-nlp/Mistral-Small-24B-SimpleRL-Zoo qwen-boxed
qwen2.5-32b-base Qwen/Qwen2.5-32B qwen-boxed
qwen2.5-32b-simplerl hkust-nlp/Qwen-2.5-32B-SimpleRL-Zoo qwen-boxed"

echo "== $(date)  zoo_redo: downloading with retries"
while read -r tag model rest; do
  for try in 1 2 3 4 5 6; do
    hf download "$model" --exclude "*.pth" --exclude "original/*" --exclude "consolidated*" --exclude "*.bin" \
      > /dev/null 2>&1 \
      && { echo "   $(date +%T) on disk: $model"; break; }
    echo "   $(date +%T) retry $try: $model"; sleep 60
  done
done <<< "$SPECS"

until grep -q "zoo done" out/zoo.log 2>/dev/null; do sleep 60; done
echo "== $(date)  zoo.sh done; checking for failures"
missing_gen() {  # tags whose generation file is missing or empty
  while read -r tag _; do [ -s "out/generations/$tag.jsonl" ] || echo "$tag"; done <<< "$SPECS"
}
redo=($(missing_gen))
for tag in "${redo[@]}"; do
  read -r _ model template extra <<< "$(grep "^$tag " <<< "$SPECS")"
  gpus=2; [[ $tag == qwen2.5-32b-* ]] && gpus=2,3
  echo "== $(date +%T)  GPU $gpus: regenerate $tag"
  CUDA_VISIBLE_DEVICES=$gpus python src/02_generate.py --model "$model" --tag "$tag" --template "$template" $extra \
    > "out/generations/$tag.log" 2>&1 || echo "!! $tag failed again: see out/generations/$tag.log"
done
relabel=($(python - "$SPECS" <<'PY'
import json, os, sys
for line in sys.argv[1].splitlines():
    t = line.split()[0]
    gen, lab = f"out/generations/{t}.jsonl", f"out/labels/{t}.jsonl"
    if not (os.path.exists(gen) and os.path.getsize(gen)):
        continue
    if not os.path.exists(lab) or any(json.loads(l)["label"] == "parse_error" for l in open(lab)):
        print(t)
PY
))
if [ ${#relabel[@]} -gt 0 ]; then
  echo "== $(date +%T)  GPU 2,3: relabel ${relabel[*]}"
  CUDA_VISIBLE_DEVICES=2,3 python src/03_label.py --judge "$JUDGE" --prompt paper --tags "${relabel[@]}" \
    > out/labels/zoo-redo.log 2>&1 || echo "!! relabeling failed: see out/labels/zoo-redo.log"
fi
if [ ${#redo[@]} -gt 0 ] || [ ${#relabel[@]} -gt 0 ]; then
  python src/04_metrics.py > out/zoo_metrics.log 2>&1 || echo "!! metrics failed: see out/zoo_metrics.log"
fi
echo "== $(date)  zoo_redo done (regenerated: ${redo[*]:-none}; relabeled: ${relabel[*]:-none})"
