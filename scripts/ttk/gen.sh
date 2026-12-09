#!/usr/bin/env bash
# Idea 1, step 1 (Dec 2): start one Qwen3.5-27B server per GPU in $GPUS (ports 8420, 8421, ...), wait until they are up,
# generate multi-strategy solutions (src/ttk/gen_multistrat.py -> out/idea1/multistrat.jsonl), then stop the servers.
#   tmux new -d -s saatvik-idea1 "env GPUS=1,4 /data/szp6118/Multitudes/scripts/ttk/gen.sh"   (log out/idea1/gen.log)
# Resumable: rerunning skips what is already written.
GPUS=${GPUS:-1,4}
cd /data/szp6118/Multitudes
mkdir -p out/idea1
LOG=out/idea1/gen.log
URLS=""; PORT=8420; SESS=()
for G in ${GPUS//,/ }; do
  tmux new -d -s saatvik-idea1-srv$G "GPU=$G PORT=$PORT scripts/measure/judge_server.sh 2>&1 | tee out/idea1/server_gpu$G.log"
  SESS+=(saatvik-idea1-srv$G); URLS="$URLS${URLS:+,}http://localhost:$PORT/v1"; PORT=$((PORT+1))
done
echo "idea1 gen: servers starting on GPUs $GPUS ($URLS) $(date)" | tee -a $LOG
for U in ${URLS//,/ }; do
  for i in $(seq 1 90); do curl -s -m 5 $U/models > /dev/null && break; sleep 20; done
  curl -s -m 5 $U/models > /dev/null || { echo "server $U did not come up, stopping $(date)" | tee -a $LOG; for S in "${SESS[@]}"; do tmux kill-session -t $S; done; exit 1; }
done
echo "idea1 gen: servers up, generating $(date)" | tee -a $LOG
URLS=$URLS /data/szp6118/conda-envs/cbd/bin/python src/ttk/gen_multistrat.py "$@" 2>&1 | tee -a $LOG
for S in "${SESS[@]}"; do tmux kill-session -t $S; done
echo "idea1 gen: finished, servers stopped (GPUs $GPUS free) $(date)" | tee -a $LOG
