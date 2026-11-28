#!/usr/bin/env bash
# Nov 23 one-off: free GPU 4 for another task. Run 1 (iv_full) keeps going on GPUs 4-6 under the old loop
# (scripts/stage2_main.sh, tmux saatvik-main). The old loop's queued runs are on hold (out/stage2/hold/*, checked by
# src/stage2/run_oat.py), so once run 1 ends they skip and the loop finishes. Then this lifts the holds and starts
# runs 2-4 on GPUs 5,6 (judge stays on GPU 7) with scripts/stage2_runs.sh in tmux saatvik-main2.
#   tmux new -d -s saatvik-switch /data/szp6118/Multitudes/scripts/stage2_switch.sh
S=/data/szp6118/Multitudes/out/stage2/main_status.log
until grep -q "^all done" $S && ! tmux has-session -t saatvik-main 2>/dev/null; do sleep 30; done
until ! nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -q "oat-main"; do sleep 10; done
rm -f /data/szp6118/Multitudes/out/stage2/hold/oat-main-*
echo "switch: old loop done, runs 2-4 move to GPUs 5,6 (GPU 4 freed) $(date)" | tee -a $S
tmux new -d -s saatvik-main2 "env GPUS=5,6 RUNS='i_grpo iii_novelty ii_mindsets' /data/szp6118/Multitudes/scripts/stage2_runs.sh"
