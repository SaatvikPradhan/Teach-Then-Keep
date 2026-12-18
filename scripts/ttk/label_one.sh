#!/usr/bin/env bash
# Dec 16: strategy labels for models whose MATH-500 answers already exist (second seeds), on ONE GPU, through the queue:
#   gpuq add --name ttk-label-A2 --gpus 3 --cwd /data/szp6118/Multitudes -- "MODELS=A2 scripts/ttk/label_one.sh"
# Same judge (Qwen3.5-27B, hint-blind prompt), masking and code rules as every row of out/idea1/eval.md, via
# src/ttk/eval_idea1.py. Writes out/idea1/eval/<MODEL>_text_*.blind.jsonl and _code_*.coded.jsonl, then updates eval.md.
MODELS=${MODELS:?set MODELS, e.g. A2}; GPU=${GPU:?set GPU}; PORT=${PORT:-8423}
R=/data/szp6118/Multitudes; cd $R
if [ -n "$WAIT_JOB" ]; then  # e.g. ttk-C2: wait (max 90 min) until that queue job is over, so its answers are complete
  for i in $(seq 1 270); do ls /data/szp6118/gpuq/running/*-$WAIT_JOB.* > /dev/null 2>&1 || break; sleep 20; done
fi
for m in ${MODELS//,/ }; do for k in text_plain text_hints code_plain code_hints; do
  [ -s out/idea1/eval/${m}_$k.jsonl ] || { echo "missing out/idea1/eval/${m}_$k.jsonl"; exit 1; }
done; done
curl -s -m 5 http://localhost:$PORT/v1/models > /dev/null && { echo "port $PORT is already in use"; exit 1; }
cp out/idea1/eval.md out/idea1/eval.md.bak_$(date +%m%d_%H%M)
GPU=$GPU PORT=$PORT scripts/measure/judge_server.sh > out/idea1/label_server_${MODELS//,/_}.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
for i in $(seq 1 90); do curl -s -m 5 http://localhost:$PORT/v1/models > /dev/null && break
  kill -0 $SRV 2>/dev/null || { echo "judge died, see out/idea1/label_server_${MODELS//,/_}.log"; exit 1; }; sleep 10; done
curl -s -m 5 http://localhost:$PORT/v1/models > /dev/null || { echo "judge did not come up"; exit 1; }
echo "judge up on GPU $GPU $(date)"
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache PYTHONPATH=/data/szp6118/understand-r1-zero:$R/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
JUDGE_URL=http://localhost:$PORT/v1 python $R/src/ttk/eval_idea1.py run --models $MODELS --gpu $GPU
fail=0
for m in ${MODELS//,/ }; do for f in text_plain.blind text_hints.blind code_plain.coded code_hints.coded; do
  p=$R/out/idea1/eval/${m}_$f.jsonl; [ -s $p ] || { echo "!! missing $p"; fail=1; }
  [[ $f == text* ]] && echo "$m $f: $(grep -o judge_error $p 2>/dev/null | wc -l) judge errors"
done; done
echo "labels for $MODELS done (GPU $GPU free) $(date)"
exit $fail
