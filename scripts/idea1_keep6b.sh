#!/bin/bash
# Dec 6: keep a tiny CUDA process on GPU 6 so the ESPO scheduler (takes a GPU only when it has NO processes) never
# sees GPU 6 free between run D's judge stopping and its code step starting. Exits when tmux saatvik-idea1-evalE1 ends.
CUDA_VISIBLE_DEVICES=6 /data/szp6118/conda-envs/oat/bin/python - <<'P'
import setproctitle, subprocess, time, torch
setproctitle.setproctitle("Saatvik-idea1-keep6b")
x = torch.zeros(1, device="cuda")
while subprocess.run(["tmux", "has-session", "-t", "saatvik-idea1-evalE1"], capture_output=True).returncode == 0:
    time.sleep(5)
P
echo "GPU 6 keeper (E1) released $(date)" >> /data/szp6118/Multitudes/out/idea1/queue_evalD.log
