#!/usr/bin/env bash
# Watcher (Dec 5): every 60 s, look for an empty GPU among 0-7 and start the next pending keep-diversity job on it
# (scripts/keepdiv_job.sh, each in its own tmux session seungkyu-kd-<job>). Order: E0 (fast, ~4-5 h), E2, E1.
# A GPU counts as empty when it has no compute process and < 1 GB used, on two checks 60 s apart (so we don't grab
# a GPU between someone's job steps). A failed job is retried once (e.g. someone took the GPU while it loaded).
# Exits when every job has started; the jobs report in out/keepdiv/watch.log and out/keepdiv/watch/<job>.status.
#   tmux new -d -s seungkyu-watch scripts/keepdiv_watch.sh
cd /data/sjl6932/Multitudes
W=out/keepdiv/watch
mkdir -p $W
JOBS=(E0 E2 E1)
GPUS=${GPUS:-"0 2 3 5 6 7"}  # Dec 5: skip 1 and 4 (slow, per the user)
LOG=out/keepdiv/watch.log
echo "watch start: jobs ${JOBS[*]} $(date)" | tee -a $LOG
declare -A seen  # gpu -> consecutive empty checks

empty_gpus() {
  local busy
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | while IFS=', ' read -r i u m; do
    (( m < 1000 )) && ! grep -q "$u" <<< "$busy" && echo $i
  done
}

while true; do
  pending=()
  for j in "${JOBS[@]}"; do
    st=$(cat $W/$j.status 2>/dev/null)
    tries=$(cat $W/$j.tries 2>/dev/null || echo 0)
    if [ -z "$st" ] || { [ "$st" = failed ] && (( tries < 2 )) && ! tmux has-session -t seungkyu-kd-$j 2>/dev/null; }; then
      pending+=($j)
    fi
  done
  (( ${#pending[@]} == 0 )) && { echo "watch: all jobs started, exiting $(date)" | tee -a $LOG; exit 0; }
  mine=$(cat $W/*.status 2>/dev/null | awk '$1 == "running" || $1 == "starting" {print $2}')
  now=$(empty_gpus)
  for g in $GPUS; do
    if grep -qx $g <<< "$now" && ! grep -qx $g <<< "$mine"; then seen[$g]=$(( ${seen[$g]:-0} + 1 )); else seen[$g]=0; fi
  done
  for g in $GPUS; do
    (( ${#pending[@]} == 0 )) && break
    if (( ${seen[$g]} >= 2 )); then
      j=${pending[0]}; pending=("${pending[@]:1}")
      echo $(( $(cat $W/$j.tries 2>/dev/null || echo 0) + 1 )) > $W/$j.tries
      echo "starting $g" > $W/$j.status
      tmux new -d -s seungkyu-kd-$j "scripts/keepdiv_job.sh $j $g"
      echo "watch: started $j on GPU $g $(date)" | tee -a $LOG
      seen[$g]=0
    fi
  done
  sleep 60
done
