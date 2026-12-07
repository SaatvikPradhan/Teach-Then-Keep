#!/usr/bin/env bash
# One keep-diversity job on one GPU (started by scripts/keepdiv_watch.sh). Writes out/keepdiv/watch/<job>.status.
#   E0  evaluate the weight mixes (mix25, mix50, mix75); SFT and run A are already evaluated by Saatvik
#   E2  2-step smoke test, then the 200-step run, then evaluate E2@200
#   E1  200-step run (KL to SFT), then evaluate E1@200
# Evaluation uses Saatvik's judge (port 8424, he said we may) when it is up; otherwise it generates first, then serves
# our own judge on this same GPU (port 8430 + GPU) to label.
#   scripts/keepdiv_job.sh E0 3
JOB=$1; GPU=$2
ME=/data/sjl6932/Multitudes
cd $ME
W=out/keepdiv/watch
mkdir -p $W
PY=/data/szp6118/conda-envs/oat/bin/python
export LD_LIBRARY_PATH=$($PY -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
S=$W/$JOB.status
say() { echo "$JOB [GPU $GPU] $* $(date)" | tee -a out/keepdiv/watch.log; }
echo "running $GPU" > $S

evaluate() {  # models
  local url=http://localhost:8424/v1
  if curl -s -m 5 $url/models > /dev/null; then
    say "eval $1 with judge $url"
    JUDGE_URL=$url $PY src/keepdiv/evaluate.py run --models $1 --gpu $GPU >> out/keepdiv/eval_$JOB.log 2>&1 || return 1
  else
    say "eval $1: judge 8424 down, generating first"
    $PY src/keepdiv/evaluate.py run --models $1 --gpu $GPU --gen-only >> out/keepdiv/eval_$JOB.log 2>&1 || return 1
    tmux new -d -s seungkyu-kd-judge-$GPU "GPU=$GPU PORT=$((8430 + GPU)) scripts/phase1_judge.sh 2>&1 | tee -a out/keepdiv/judge_gpu$GPU.log"
    for i in $(seq 1 60); do curl -s -m 5 localhost:$((8430 + GPU))/v1/models > /dev/null && break; sleep 20; done
    # the gen-only pass wrote no .blind files, so this pass only judges
    JUDGE_URL=http://localhost:$((8430 + GPU))/v1 JUDGE_THREADS=128 $PY src/keepdiv/evaluate.py run --models $1 --gpu $GPU \
      >> out/keepdiv/eval_$JOB.log 2>&1; rc=$?
    tmux kill-session -t seungkyu-kd-judge-$GPU 2>/dev/null
    return $rc
  fi
}

rc=0
case $JOB in
  E0) evaluate mix25,mix50,mix75 || rc=1 ;;
  E1|E2)
    if [ $JOB = E2 ] && ! grep -q "rl_smoke_E2 exit 0" out/keepdiv/rl_smoke_E2.log 2>/dev/null; then
      say "smoke start"
      SMOKE=1 RUN=E2 GPU=$GPU scripts/keepdiv_rl.sh > /dev/null 2>&1 || { say "smoke FAILED"; echo "failed" > $S; exit 1; }
      say "smoke ok"
    fi
    say "train start"
    RUN=$JOB GPU=$GPU scripts/keepdiv_rl.sh > /dev/null 2>&1 || rc=1
    if (( rc == 0 )); then say "train done"; evaluate $JOB || rc=1; fi ;;
  *) say "unknown job"; rc=1 ;;
esac
if (( rc == 0 )); then echo "done" > $S; say "done"; else echo "failed" > $S; say "FAILED"; fi
