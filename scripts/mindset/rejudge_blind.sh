#!/usr/bin/env bash
# Nov 28: hint-blind re-judge of the step-200 hints answers (src/mindset/rejudge_blind.py; why: out/stage2/hint_check.md).
# Starts its own judge on GPU 5, port 8419 (tmux saatvik-judge-blind), re-labels 3 hints files + a plain sanity
# subsample (~1.5 h), writes out/stage2/ckpt_eval_blind.md, then stops the judge so GPU 5 is free again.
#   tmux new -d -s saatvik-rejudge /data/szp6118/Multitudes/scripts/mindset/rejudge_blind.sh     (log out/stage2/rejudge_blind.log)
cd /data/szp6118/Multitudes
LOG=out/stage2/rejudge_blind.log
GPU=${GPU:-5}
echo "rejudge_blind: starting judge on GPU $GPU, port 8419 $(date)" | tee -a $LOG
tmux new -d -s saatvik-judge-blind "GPU=$GPU PORT=8419 scripts/measure/judge_server.sh 2>&1 | tee -a out/stage2/judge_blind_gpu$GPU.log"
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH JUDGE_URL=http://localhost:8419/v1
python src/mindset/rejudge_blind.py run 2>&1 | tee -a $LOG
echo "rejudge_blind: finished, stopping the judge (GPU $GPU free) $(date)" | tee -a $LOG
tmux kill-session -t saatvik-judge-blind 2>/dev/null
