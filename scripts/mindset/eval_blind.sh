#!/usr/bin/env bash
# Nov 30 (t31): test the hint-blind λ 2 run (main_iv_full_l2_blind, scripts/mindset/blind.sh) the same way as the others.
#   1. MATH-500 answers from its checkpoints (hints at steps 200 and 100 first, then plain at 50/100/150/200), labeled by
#      the original judge (src/mindset/ckpt_eval.py; generation on $GEN_GPU, judge on $JUDGE_GPU port 8418)
#   2. as soon as the step-200 hints answers are labeled: the hint-blind re-judge of them (src/mindset/rejudge_blind.py),
#      on the same judge, to compare with the first λ 2 run's +0.079 cross - same
#   3. alongside, pass@k with 128 samples at step 200 (src/mindset/passk.py) on $PASSK_GPU, and on $GEN_GPU once it frees
# Reports: out/stage2/ckpt_eval.md, ckpt_eval_blind.md, passk.md. Stops the judge at the end. ~3 h.
#   tmux new -d -s saatvik-evalblind /data/szp6118/Multitudes/scripts/mindset/eval_blind.sh       (log out/stage2/eval_blind.log)
GEN_GPU=${GEN_GPU:-5}
JUDGE_GPU=${JUDGE_GPU:-6}
PASSK_GPU=${PASSK_GPU:-7}
cd /data/szp6118/Multitudes
S2=out/stage2
LOG=$S2/eval_blind.log
JUDGE=http://localhost:8418/v1
echo "eval_blind: start, generation GPU $GEN_GPU, judge GPU $JUDGE_GPU (8418), pass@k GPU $PASSK_GPU $(date)" | tee -a $LOG
tmux new -d -s saatvik-passk "PASSK_GPUS=$PASSK_GPU,$GEN_GPU /data/szp6118/Multitudes/scripts/mindset/passk.sh queue"
if ! curl -s -m 10 $JUDGE/models > /dev/null; then
  tmux new -d -s saatvik-judge2 "GPU=$JUDGE_GPU PORT=8418 /data/szp6118/Multitudes/scripts/measure/judge_server.sh 2>&1 | tee -a $S2/judge_gpu$JUDGE_GPU.log"
  for i in $(seq 1 60); do curl -s -m 5 $JUDGE/models > /dev/null && break; sleep 20; done
  curl -s -m 10 $JUDGE/models > /dev/null || { echo "eval_blind: judge did not come up on GPU $JUDGE_GPU, stopping $(date)" | tee -a $LOG; tmux kill-session -t saatvik-judge2; exit 1; }
fi
echo "eval_blind: judge up $(date)" | tee -a $LOG
(  # step 2, in the background once its input exists
  until [ -f $S2/ckpt_eval/iv_full_l2_blind_s200_hints.typed.jsonl ]; do sleep 60; done
  echo "eval_blind: step-200 hints labeled, starting the hint-blind re-judge $(date)" | tee -a $LOG
  PATH=/data/szp6118/conda-envs/cbd/bin:$PATH JUDGE_URL=$JUDGE python src/mindset/rejudge_blind.py run >> $S2/rejudge_blind.log 2>&1
  echo "eval_blind: hint-blind re-judge done (out/stage2/ckpt_eval_blind.md) $(date)" | tee -a $LOG
) &
REJ=$!
EVAL_GPU=$GEN_GPU /data/szp6118/Multitudes/scripts/mindset/ckpt_eval.sh queue
echo "eval_blind: checkpoint answers done (out/stage2/ckpt_eval.md) $(date)" | tee -a $LOG
wait $REJ
tmux kill-session -t saatvik-judge2 2>/dev/null
echo "eval_blind: all labeling done, judge stopped (GPU $JUDGE_GPU free); pass@k continues in tmux saatvik-passk $(date)" | tee -a $LOG
