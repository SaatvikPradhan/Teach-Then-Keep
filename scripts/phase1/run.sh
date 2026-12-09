#!/usr/bin/env bash
# Phase 1 (src/phase1/phase1.py): forced-opening steerability, no training.
# GPU $GEN_GPU (default 1) generates (base, then plain GRPO step 200), then runs the judge (tmux seungkyu-judge,
# port 8431). If GPU $EXTRA_GPU (default 0) is empty at that point, a second judge runs there (port 8432).
# Assumes build/confirm/select are done (out/phase1/openings.jsonl).
#   tmux new -d -s seungkyu-phase1 scripts/phase1/run.sh
cd "$(dirname "$0")/.."
GEN_GPU=${GEN_GPU:-1}
EXTRA_GPU=${EXTRA_GPU:-0}
export HF_HOME=/data/sjl6932/hf_cache VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PROCESS_NAME_PREFIX=Seungkyu \
  VLLM_ENABLE_V1_MULTIPROCESSING=0
P=/data/szp6118/conda-envs/oat/bin/python
O=out/phase1
S=$O/status.log
echo "phase1 start $(date)" | tee -a $S
for m in base grpo200; do
  if [ ! -f $O/gen_$m.jsonl ]; then
    echo "gen $m start on GPU $GEN_GPU $(date)" | tee -a $S
    CUDA_VISIBLE_DEVICES=$GEN_GPU $P src/phase1/phase1.py gen --model $m > $O/gen_$m.log 2>&1
    [ -f $O/gen_$m.jsonl ] && echo "gen $m done: $(grep -E 'phase1|accuracy' $O/gen_$m.log | grep accuracy | tr '\n' ' ') $(date)" | tee -a $S \
      || { echo "gen $m FAILED $(date)" | tee -a $S; exit 1; }
  fi
done
start_judge() {  # gpu port session
  if ! curl -s -m 5 localhost:$2/v1/models > /dev/null; then
    tmux new -d -s $3 "GPU=$1 PORT=$2 scripts/phase1/judge.sh 2>&1 | tee -a $O/judge_gpu$1.log"
  fi
}
start_judge $GEN_GPU 8431 seungkyu-judge
URLS=http://localhost:8431/v1
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $EXTRA_GPU)
if (( used < 1000 )); then start_judge $EXTRA_GPU 8432 seungkyu-judge0; URLS=$URLS,http://localhost:8432/v1; fi
for i in $(seq 1 60); do curl -s -m 5 localhost:8431/v1/models > /dev/null && break; sleep 20; done
sleep 60  # give the second judge time too; judge_calls uses whichever are up
export JUDGE_URL=$URLS
echo "judges: $URLS $(date)" | tee -a $S
# smoke first: catches judge/report bugs in a minute instead of after hours
if [ -f $O/gen_base_smoke.jsonl ] && [ ! -f $O/gen_base_smoke.typed.jsonl ]; then
  $P src/phase1/phase1.py judge $O/gen_base_smoke.jsonl > $O/judge_smoke.log 2>&1
  $P src/phase1/phase1.py report --smoke > /dev/null 2>> $O/judge_smoke.log \
    && echo "smoke judge+report ok $(date)" | tee -a $S || { echo "smoke FAILED $(date)" | tee -a $S; exit 1; }
fi
for m in base grpo200; do
  if [ ! -f $O/gen_$m.typed.jsonl ]; then
    echo "judge $m start $(date)" | tee -a $S
    $P src/phase1/phase1.py judge $O/gen_$m.jsonl 2>&1 | grep -v "HTTP" > $O/judge_$m.log
    [ -f $O/gen_$m.typed.jsonl ] && echo "judge $m done $(date)" | tee -a $S || { echo "judge $m FAILED $(date)" | tee -a $S; exit 1; }
  fi
done
$P src/phase1/phase1.py report > /dev/null && echo "report written $O/report.md $(date)" | tee -a $S
tmux kill-session -t seungkyu-judge0 2>/dev/null
tmux kill-session -t seungkyu-judge 2>/dev/null
echo "phase1 done, judges stopped $(date)" | tee -a $S
