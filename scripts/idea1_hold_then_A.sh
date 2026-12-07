#!/usr/bin/env bash
# Dec 3: keep GPU $HOLD (ours) allocated while the go/no-go check (tmux saatvik-idea1q) still runs on GPUs $NEXT,
# then release it and start RL run A on $HOLD,$NEXT (scripts/idea1_rl.sh). The holder shows in nvidia-smi as
# Saatvik-idea1-A.
#   tmux new -d -s saatvik-idea1-A "env HOLD=2 NEXT=3,6 /data/szp6118/Multitudes/scripts/idea1_hold_then_A.sh"
HOLD=${HOLD:-2}
NEXT=${NEXT:-3,6}
cd /data/szp6118/Multitudes
LOG=out/idea1/rl_A.log
CUDA_VISIBLE_DEVICES=$HOLD /data/szp6118/conda-envs/oat/bin/python -c "
import setproctitle, time, torch
setproctitle.setproctitle('Saatvik-idea1-A')
x = torch.empty(int(60e9) // 2, dtype=torch.bfloat16, device='cuda')
while True: time.sleep(60)" &
H=$!
echo "run A: GPU $HOLD allocated, waiting for the check (tmux saatvik-idea1q) to free GPUs $NEXT $(date)" | tee -a $LOG
while tmux has-session -t saatvik-idea1q 2>/dev/null; do sleep 30; done
kill $H; wait $H 2>/dev/null; sleep 20
echo "run A: starting on GPUs $HOLD,$NEXT $(date)" | tee -a $LOG
RUN=A GPUS=$HOLD,$NEXT scripts/idea1_rl.sh
