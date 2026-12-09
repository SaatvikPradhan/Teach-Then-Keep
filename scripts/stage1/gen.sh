#!/usr/bin/env bash
# Stage 1: 8 samples per MATH train L3-5 problem from Qwen2.5-Math-1.5B base (qwen-boxed, 3,072-token cap as in the
# base-vs-RL runs), split over GPUs 1-4, merged into out/stage1/gen/math15-train.jsonl.            ~20-30 min
#   tmux new -d -s saatvik-s1gen /data/szp6118/Multitudes/scripts/stage1/gen.sh
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=/data/szp6118/hf_cache VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p out/stage1/gen
GPUS=(1 2 3 4)
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} python src/measure/02_generate.py --model /data/szp6118/models/Qwen2.5-Math-1.5B \
    --tag math15-train-s$i --problems data/stage1/math_train.jsonl --shard $i/4 --n 8 --max-tokens 3072 \
    --seed $i --gen-dir stage1/gen > out/stage1/gen/math15-train-s$i.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
[ $fail = 0 ] || { echo "a shard failed"; exit 1; }
cat out/stage1/gen/math15-train-s{0,1,2,3}.jsonl > out/stage1/gen/math15-train.jsonl
python - <<'PY'
import json
rows=[json.loads(l) for l in open("out/stage1/gen/math15-train.jsonl")]
c=sum(r["correct"] for r in rows); p={r["problem_id"] for r in rows if r["correct"]}
print(f"{len(rows)} samples, {c} correct ({c/len(rows):.1%}), problems solved at least once {len(p)}")
PY
echo "stage1 gen done $(date)"
