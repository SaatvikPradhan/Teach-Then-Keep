#!/usr/bin/env bash
# Option C data (Dec 12): per-problem strategy types from all 21, then the multi-strategy SFT set.
# Starts one Qwen3.5-27B server per GPU in $GPUS (ports 8431+), then
#   1. src/ttk/applicable.py              -> data/optc/applicable.jsonl (+ .md)   fitting types per problem
#   2. src/ttk/gen_multistrat.py          -> out/optc/multistrat.jsonl            2 solutions per (problem, type)
#   3. src/ttk/filter_multistrat.py       -> out/optc/judged.jsonl, filter.md      correct + hint-blind judge agrees
#   4. src/ttk/build_sft.py --optc        -> data/optc/sft.jsonl (+ sft_stats.md)
# and stops the servers. Every step is resumable. Log out/optc/optc.log.
#   tmux new -d -s saatvik-optc "env GPUS=2,3,5 /data/szp6118/Multitudes/scripts/ttk/optc.sh"
GPUS=${GPUS:-2,3,5}
cd /data/szp6118/Multitudes
mkdir -p out/optc data/optc
LOG=out/optc/optc.log
PY=/data/szp6118/conda-envs/cbd/bin/python
URLS=""; PORT=8431; SESS=()
for G in ${GPUS//,/ }; do
  tmux new -d -s saatvik-optc-srv$G "GPU=$G PORT=$PORT scripts/measure/judge_server.sh 2>&1 | tee out/optc/server_gpu$G.log"
  SESS+=(saatvik-optc-srv$G); URLS="$URLS${URLS:+,}http://localhost:$PORT/v1"; PORT=$((PORT+1))
done
stop() { for S in "${SESS[@]}"; do tmux kill-session -t $S 2>/dev/null; done; }
echo "optc: servers starting on GPUs $GPUS ($URLS) $(date)" | tee -a $LOG
for U in ${URLS//,/ }; do
  for i in $(seq 1 90); do curl -s -m 5 $U/models > /dev/null && break; sleep 20; done
  curl -s -m 5 $U/models > /dev/null || { echo "server $U did not come up, stopping $(date)" | tee -a $LOG; stop; exit 1; }
done
set -o pipefail
echo "optc: 1/4 applicable types $(date)" | tee -a $LOG
URLS=$URLS $PY src/ttk/applicable.py 2>&1 | tee -a $LOG || { stop; exit 1; }
echo "optc: 2/4 generation $(date)" | tee -a $LOG
URLS=$URLS $PY src/ttk/gen_multistrat.py --types-file data/optc/applicable.jsonl --out out/optc/multistrat.jsonl 2>&1 | tee -a $LOG || { stop; exit 1; }
echo "optc: 3/4 filter $(date)" | tee -a $LOG
FILTER_DIR=out/optc JUDGE_URL=$URLS PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src /data/szp6118/conda-envs/oat/bin/python src/ttk/filter_multistrat.py 2>&1 | tee -a $LOG || { stop; exit 1; }
stop
echo "optc: 4/4 SFT set $(date)" | tee -a $LOG
$PY src/ttk/build_sft.py --optc 2>&1 | tee -a $LOG
echo "optc: done, servers stopped (GPUs $GPUS free) $(date)" | tee -a $LOG
