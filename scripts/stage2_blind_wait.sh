#!/usr/bin/env bash
# Nov 28: wait until any 3 GPUs are free (never GPU 0), then start the hint-blind λ 2 run on them
# (scripts/stage2_blind.sh): the first two train, the third serves the judge. A GPU counts as free when it has no
# process and under 1 GB in use in two checks 5 min apart, so a GPU between two stages of someone's job isn't taken.
#   tmux new -d -s saatvik-blind /data/szp6118/Multitudes/scripts/stage2_blind_wait.sh
#   stage2_blind_wait.sh --check     # just print which GPUs count as free right now
# Optional env: SKIP="0" (GPUs never to take, space-separated), NEED=3 (last one is the judge), EVERY=300 (seconds).
SKIP=${SKIP:-0}
NEED=${NEED:-3}
EVERY=${EVERY:-300}
STATUS=/data/szp6118/Multitudes/out/stage2/blind_status.log

free_gpus() {  # indices with no compute process and < 1000 MiB used, minus SKIP
  local busy
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | while IFS=', ' read -r i u m; do
    [[ " $SKIP " == *" $i "* ]] && continue
    [[ -n "$busy" ]] && grep -q "$u" <<< "$busy" && continue
    (( m < 1000 )) && echo "$i"
  done
}

if [[ "$1" == "--check" ]]; then echo "free now: $(free_gpus | tr '\n' ' ')"; exit 0; fi

echo "blind wait: waiting for $NEED free GPUs (never GPU $SKIP), checking every $EVERY s $(date)" | tee -a $STATUS
prev=""
while true; do
  now=$(free_gpus | sort)
  both=($(comm -12 <(echo "$prev") <(echo "$now") | grep . | sort -n))
  (( ${#both[@]} >= NEED )) && break
  prev=$now
  sleep $EVERY
done
TRAIN=$(IFS=,; echo "${both[*]:0:NEED-1}")
JUDGE=${both[NEED-1]}
echo "blind wait: GPUs ${both[*]} free, starting with GPUS=$TRAIN JUDGE_GPU=$JUDGE $(date)" | tee -a $STATUS
exec env GPUS=$TRAIN JUDGE_GPU=$JUDGE /data/szp6118/Multitudes/scripts/stage2_blind.sh
