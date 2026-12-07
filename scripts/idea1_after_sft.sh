#!/usr/bin/env bash
# Idea 1 queue (Dec 3): wait for the SFT run (tmux saatvik-idea1sft) to finish, then
#   step 4: the go/no-go check (scripts/idea1_eval.sh, MODELS=base,grpo,sft; generation on G1, judge on G2, port 8423)
#   step 5: the 2-step smoke test of RL run B on 1 training GPU (scripts/idea1_rl.sh SMOKE=1 RUN=B)
#     with G3 set: on G3 at the same time as step 4, sharing step 4's judge (saves ~30 min)
#     without G3:  after step 4, training on G1, its own judge on G2
# Stops if the SFT model is missing. Log out/idea1/queue.log.
#   tmux new -d -s saatvik-idea1q "env G1=3 G2=6 G3=2 /data/szp6118/Multitudes/scripts/idea1_after_sft.sh"
G1=${G1:-0}
G2=${G2:-6}
G3=${G3:-}
cd /data/szp6118/Multitudes
LOG=out/idea1/queue.log
echo "queue: waiting for SFT (tmux saatvik-idea1sft) $(date)" | tee -a $LOG
while tmux has-session -t saatvik-idea1sft 2>/dev/null; do sleep 60; done
[ -f out/idea1/sft/config.json ] || { echo "queue: no SFT model in out/idea1/sft, stopping $(date)" | tee -a $LOG; exit 1; }
echo "queue: step 4 go/no-go check on GPUs $G1 (gen) + $G2 (judge) $(date)" | tee -a $LOG
GEN_GPU=$G1 JUDGE_GPU=$G2 MODELS=base,grpo,sft scripts/idea1_eval.sh &
EVAL=$!
if [ -n "$G3" ]; then
  for i in $(seq 1 90); do curl -s -m 5 http://localhost:8423/v1/models > /dev/null && break; sleep 20; done
  echo "queue: step 5 smoke test of run B on GPU $G3, sharing the eval judge (8423) $(date)" | tee -a $LOG
  SMOKE=1 RUN=B GPUS=$G3 JUDGE_PORT=8423 scripts/idea1_rl.sh
  tail -3 out/idea1/rl_smoke_B.log | tee -a $LOG
  echo "queue: smoke test done, GPU $G3 free $(date)" | tee -a $LOG
fi
wait $EVAL
grep -E "GO|pass|FAIL" out/idea1/eval.md | tee -a $LOG
if [ -z "$G3" ]; then
  echo "queue: step 5 smoke test of run B on GPUs $G1 (train) + $G2 (judge) $(date)" | tee -a $LOG
  SMOKE=1 RUN=B GPUS=$G1 JUDGE_GPU=$G2 scripts/idea1_rl.sh
  tail -3 out/idea1/rl_smoke_B.log | tee -a $LOG
fi
echo "queue: done, GPUs $G1 $G2 $G3 free $(date)" | tee -a $LOG
