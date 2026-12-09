#!/usr/bin/env bash
# Nov 28: checkpoint comparison for the λ 2 run (iv_full_l2), queued to start when its training ends.
# Waits for "iv_full_l2 exit" in extra_status.log and for the training processes to leave GPUs 3,4; then samples the
# checkpoints on GPU 3 (plain at steps 50/100/150/200, hints at 100/200; src/mindset/ckpt_eval.py) and labels them on
# the training judge (GPU 2, port 8417). GPU 4 is left free (the user's choice: one judge, ~1 h slower). Rewrites
# out/stage2/ckpt_eval.md with all runs, then stops the judge so GPUs 2 and 3 are free too.
#   tmux new -d -s saatvik-ckpteval-l2 /data/szp6118/Multitudes/scripts/mindset/ckpt_eval_l2.sh     (log out/stage2/ckpt_eval.log)
S=/data/szp6118/Multitudes/out/stage2/extra_status.log
LOG=/data/szp6118/Multitudes/out/stage2/ckpt_eval.log
until grep -q "^iv_full_l2 exit" $S; do sleep 60; done
until ! nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -q "oat-extra"; do sleep 10; done
echo "ckpt_eval_l2: training done ($(grep '^iv_full_l2 exit' $S | tail -1)); comparing on GPU 3, judge GPU 2, GPU 4 free $(date)" | tee -a $LOG
EVAL_GPU=3 /data/szp6118/Multitudes/scripts/mindset/ckpt_eval.sh queue
echo "ckpt_eval_l2: comparison finished, stopping the judge (GPUs 2, 3 free) $(date)" | tee -a $LOG
tmux kill-session -t saatvik-judge 2>/dev/null
