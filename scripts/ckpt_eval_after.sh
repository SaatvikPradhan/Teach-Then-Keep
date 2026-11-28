#!/usr/bin/env bash
# Nov 24: the user freed GPUs 1 and 2, so the checkpoint comparison (scripts/ckpt_eval.sh) waits for the last main run
# to finish, then samples every remaining checkpoint on GPU 5 and labels strategies on the training judge (GPU 7, 8417).
#   tmux new -d -s saatvik-ckpteval-after /data/szp6118/Multitudes/scripts/ckpt_eval_after.sh
S=/data/szp6118/Multitudes/out/stage2/main_status.log
until [ "$(grep -c '^all done' $S)" -ge 2 ] && ! tmux has-session -t saatvik-main2 2>/dev/null; do sleep 60; done
until ! nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -q "oat-main"; do sleep 10; done
echo "ckpt_eval: main runs done, comparing the remaining checkpoints on GPU 5 $(date)" | tee -a $S
EVAL_GPU=5 exec /data/szp6118/Multitudes/scripts/ckpt_eval.sh queue
