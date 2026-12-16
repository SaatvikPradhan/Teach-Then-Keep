#!/usr/bin/env bash
# Dec 12 ~9 PM: GPU 5 was taken by another user, so run14's SFT check (judge on GPU 5) would fail.
# Waits for run14's SFT to finish and stops the run14 chain before its eval. Then:
#   - judge on GPU 3 (port 8423) right away -> the 1.5B preview (saatvik-optc15) labels with it
#   - SFT check generation on GPU 2, then stops the judge.
# RL smoke is left for later: STEPS=smoke TRAIN=2,3 JUDGE_GPU=<free> scripts/scale/run14.sh
cd /data/szp6118/Multitudes
LOG=out/scale/run14.log
until grep -q 'run14: 2/3' $LOG; do sleep 5; done
tmux kill-session -t saatvik-scale14 2>/dev/null
tmux kill-session -t saatvik-idea1eval-srv 2>/dev/null
sleep 20
echo "run14 (fix): judge on GPU 3, gen on GPU 2 (no lending, user 9:30 PM) $(date)" | tee -a $LOG
tmux new -d -s saatvik-idea1eval-srv "GPU=3 PORT=8423 scripts/measure/judge_server.sh 2>&1 | tee out/idea1/eval_server.log"
until curl -s -m 5 http://localhost:8423/v1/models > /dev/null; do sleep 20; done
echo "run14 (fix): SFT check, gen GPU 2, judge GPU 3 $(date)" | tee -a $LOG
env GEN_GPU=2 JUDGE_GPU=3 MODELS=sft14 EVAL_KINDS=text EVAL_DIR=$PWD/out/scale/eval \
  EVAL_REPORT=$PWD/out/scale/eval.md scripts/ttk/eval.sh 2>&1 | tee -a $LOG
until ! tmux has-session -t saatvik-optc15 2>/dev/null; do sleep 60; done
tmux kill-session -t saatvik-idea1eval-srv
echo "run14 (fix): done, GPUs 2,3 free; RL smoke not run $(date)" | tee -a $LOG
