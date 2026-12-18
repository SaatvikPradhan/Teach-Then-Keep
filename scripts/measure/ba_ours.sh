#!/usr/bin/env bash
# Dec 15: our trained 1.5B models on the 80 Beyond Accuracy problems (AMC 10/12 and AIME; 79 are scored), one after the
# other on ONE GPU. Same prompt and sampling as the MATH-500 evaluation (qwen-math template, temperature 1, top_p 1,
# 3000 tokens), no hints, 128 samples per problem as in s128.sh. Generation and grading only: no judge, no API calls.
# Output out/ba_ours/gen/<tag>.{jsonl,txt,log}; rows have the format 03_label.py and 04_metrics.py read.
# A second copy on another GPU can share the list (a model being generated holds a "running" <tag>.txt until its real one
# is written): MODELS="base UL OB grpo" works from the other end.
# Restarting skips the models that are done. Add PE and DA to MODELS once they have a step-200 checkpoint.
#   tmux new -d -s saatvik-ba "GPU=1 /data/szp6118/Multitudes/scripts/measure/ba_ours.sh"
GPU=${GPU:?set GPU}
MODELS=${MODELS:-sft A B C grpo OB UL base}
N=${N:-128}
cd /data/szp6118/Multitudes
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=/data/szp6118/hf_cache VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_VISIBLE_DEVICES=$GPU
D=out/ba_ours/gen; mkdir -p $D
LOG=out/ba_ours/run.log
say() { echo "$(date '+%m-%d %H:%M') $*" | tee -a $LOG; }
ckpt() {  # newest finished step-200 model of a run
  ls -td $1/debug_*/saved_models/step_00200 2>/dev/null | head -1
}
path() {
  case $1 in
    base) echo /data/szp6118/models/Qwen2.5-Math-1.5B ;;
    sft) echo out/idea1/sft ;;
    grpo) ckpt out/stage2/main_i_grpo ;;
    A|B|C|D) ckpt out/idea1/rl_$1 ;;
    UL|OB|PE|DA) ckpt /data/sjl6932/Multitudes/out/baselines/rl_$1 ;;
  esac
}
for m in $MODELS; do p=$(path $m); [ -f "$p/config.json" ] || { say "no checkpoint for $m ($p), stopping"; exit 1; }; done
used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 1000 ] || { say "GPU $GPU is in use ($used MiB), stopping"; exit 1; }
say "start on GPU $GPU: $MODELS ($N samples)"
for m in $MODELS; do
  tag=ttk-$m
  [ -s $D/$tag.txt ] && { say "$m already done or claimed"; continue; }
  pgrep -f "Saatvik-gen-$tag\$" > /dev/null && { say "$m is running on another GPU"; continue; }
  echo "running on GPU $GPU since $(date)" > $D/$tag.txt
  say "$m: $(path $m)"
  if python src/measure/02_generate.py --model "$(path $m)" --tag $tag --template qwen-math --top-p 1.0 --max-tokens 3000 \
       --n $N --gen-dir ba_ours/gen > $D/$tag.log 2>&1; then
    grep -E "^all|truncated" $D/$tag.txt | while read -r l; do say "  $m: $l"; done
  else
    rm -f $D/$tag.txt
    say "!! $m failed, see $D/$tag.log"; FAIL=1
  fi
done
say "done (GPU $GPU free)"
exit ${FAIL:-0}
