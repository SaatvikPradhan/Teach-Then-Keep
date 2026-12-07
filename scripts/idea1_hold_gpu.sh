#!/usr/bin/env bash
# Dec 3: hold GPU $G (ours) under the name Saatvik-idea1-A from when the check's generation ends until the check
# (tmux saatvik-idea1q) ends; run A (scripts/idea1_hold_then_A.sh) then takes it.
G=${G:-3}
cd /data/szp6118/Multitudes
while pgrep -f "Saatvik-codestrat-sft|ckpt_eval.py gen|code_strategy.py gen" > /dev/null; do sleep 15; done
echo "GPU $G held $(date)" >> out/idea1/rl_A.log
CUDA_VISIBLE_DEVICES=$G /data/szp6118/conda-envs/oat/bin/python - <<'P'
import setproctitle, subprocess, time, torch
setproctitle.setproctitle("Saatvik-idea1-A")
x = torch.empty(int(60e9) // 2, dtype=torch.bfloat16, device="cuda")
while subprocess.run(["tmux", "has-session", "-t", "saatvik-idea1q"], capture_output=True).returncode == 0:
    time.sleep(5)
P
echo "GPU $G hold released $(date)" >> out/idea1/rl_A.log
