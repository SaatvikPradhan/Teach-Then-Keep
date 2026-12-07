#!/usr/bin/env bash
# Phase 1b length sweep (src/phase1/phase1.py lengths/gen --set len/report_len): base on GPU 0 and Oat-Zero on GPU 1
# generate in parallel, then a judge on each GPU, judge both, write out/phase1/report_len.md, stop the judges.
# Assumes out/phase1/openings_len.jsonl (phase1.py lengths).
#   tmux new -d -s seungkyu-len scripts/phase1_len.sh
cd "$(dirname "$0")/.."
export HF_HOME=/data/sjl6932/hf_cache VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PROCESS_NAME_PREFIX=Seungkyu \
  VLLM_ENABLE_V1_MULTIPROCESSING=0
P=/data/szp6118/conda-envs/oat/bin/python
O=out/phase1
S=$O/status_len.log
echo "len start $(date)" | tee -a $S
gpu=0
for m in base oatzero; do
  if [ ! -f $O/gen_len_$m.jsonl ]; then
    CUDA_VISIBLE_DEVICES=$gpu $P src/phase1/phase1.py gen --set len --model $m > $O/gen_len_$m.log 2>&1 &
  fi
  gpu=$((gpu + 1))
done
wait
for m in base oatzero; do
  [ -f $O/gen_len_$m.jsonl ] && echo "gen len $m done: $(grep accuracy $O/gen_len_$m.log | sed 's/.*INFO //' | tr '\n' ' ') $(date)" | tee -a $S \
    || { echo "gen len $m FAILED $(date)" | tee -a $S; exit 1; }
done
tmux new -d -s seungkyu-judge "GPU=1 PORT=8431 scripts/phase1_judge.sh 2>&1 | tee -a $O/judge_gpu1.log"
tmux new -d -s seungkyu-judge0 "GPU=0 PORT=8432 scripts/phase1_judge.sh 2>&1 | tee -a $O/judge_gpu0.log"
for i in $(seq 1 60); do curl -s -m 5 localhost:8431/v1/models > /dev/null && curl -s -m 5 localhost:8432/v1/models > /dev/null && break; sleep 20; done
export JUDGE_URL=http://localhost:8431/v1,http://localhost:8432/v1
for m in base oatzero; do
  if [ ! -f $O/gen_len_$m.typed.jsonl ]; then
    echo "judge len $m start $(date)" | tee -a $S
    $P src/phase1/phase1.py judge $O/gen_len_$m.jsonl 2>&1 | grep -v HTTP > $O/judge_len_$m.log
    [ -f $O/gen_len_$m.typed.jsonl ] && echo "judge len $m done $(date)" | tee -a $S || { echo "judge len $m FAILED $(date)" | tee -a $S; exit 1; }
  fi
done
$P src/phase1/phase1.py report_len > /dev/null 2>> $S && echo "report_len written $(date)" | tee -a $S || echo "report_len FAILED $(date)" | tee -a $S
tmux kill-session -t seungkyu-judge0 2>/dev/null; tmux kill-session -t seungkyu-judge 2>/dev/null
echo "len done, judges stopped $(date)" | tee -a $S
