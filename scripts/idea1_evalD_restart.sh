#!/bin/bash
# Restart of run D's eval (Dec 6): the judge already runs in tmux saatvik-idea1eval-srv on GPU 6.
cd /data/szp6118/Multitudes
L=out/idea1/queue_evalD.log
until curl -s -m 5 http://localhost:8423/v1/models >/dev/null; do sleep 10; done
echo "eval D (restart): judge up on GPU 6, generating on GPUs 2,3 $(date)" | tee -a $L
GEN_GPU=2,3 JUDGE_GPU=6 MODELS=D scripts/idea1_eval.sh 2>&1 | tee -a $L
tmux kill-session -t saatvik-idea1eval-srv
echo "eval D (restart): finished, GPUs 2,3,6 free $(date)" | tee -a $L
