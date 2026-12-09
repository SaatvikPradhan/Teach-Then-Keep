#!/usr/bin/env bash
# Idea 1, step 2 (Dec 3): judge server (Qwen3.5-27B) on $GPU, port 8422; grade + hint-blind judge the step-1 solutions
# (src/ttk/filter_multistrat.py -> out/idea1/judged.jsonl, out/idea1/filter.md); then stop the server.
#   tmux new -d -s saatvik-idea1f "env GPU=3 /data/szp6118/Multitudes/scripts/ttk/filter.sh"   (log out/idea1/filter.log)
GPU=${GPU:-3}
cd /data/szp6118/Multitudes
LOG=out/idea1/filter.log
tmux new -d -s saatvik-idea1f-srv "GPU=$GPU PORT=8422 scripts/measure/judge_server.sh 2>&1 | tee out/idea1/filter_server.log"
echo "idea1 filter: judge starting on GPU $GPU $(date)" | tee -a $LOG
for i in $(seq 1 90); do curl -s -m 5 http://localhost:8422/v1/models > /dev/null && break; sleep 20; done
curl -s -m 5 http://localhost:8422/v1/models > /dev/null || { echo "judge did not come up $(date)" | tee -a $LOG; tmux kill-session -t saatvik-idea1f-srv; exit 1; }
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
JUDGE_URL=http://localhost:8422/v1 python /data/szp6118/Multitudes/src/ttk/filter_multistrat.py 2>&1 | tee -a /data/szp6118/Multitudes/$LOG
tmux kill-session -t saatvik-idea1f-srv
echo "idea1 filter: done, judge stopped (GPU $GPU free) $(date)" | tee -a /data/szp6118/Multitudes/$LOG
