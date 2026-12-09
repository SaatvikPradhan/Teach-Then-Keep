#!/usr/bin/env bash
# Dec 7: second seed, one after the other on GPUs 2,3 (training/generation) + 5 (judge).
#   1. RL ours (RUN=B, TAG=2 -> out/idea1/rl_B2) on 2,3 + judge 5        ~21-22 h
#   2. eval B2 (16 plain + 4x4 hinted, hint-blind judge)                   ~3-4 h
#   3. RL SFT->GRPO (RUN=A, TAG=2 -> out/idea1/rl_A2) on 2,3               ~13 h
#   4. eval A2                                                             ~3-4 h
# Small keeper processes hold GPUs 2,3,5 for the whole chain so nothing else grabs them between steps.
#   tmux new -d -s saatvik-seed2 "/data/szp6118/Multitudes/scripts/ttk/seed2.sh"
cd /data/szp6118/Multitudes
LOG=out/idea1/seed2.log
PY=/data/szp6118/conda-envs/oat/bin/python
for G in 2 3 5; do
  CUDA_VISIBLE_DEVICES=$G $PY -c "
import setproctitle, subprocess, time, torch
setproctitle.setproctitle('Saatvik-idea1-seed2')
x = torch.empty(64 * 2**20, dtype=torch.uint8, device='cuda')
while subprocess.run(['tmux', 'has-session', '-t', 'saatvik-seed2'], capture_output=True).returncode == 0:
    time.sleep(10)
" &
done
fix_eos() {  # keep the SFT model's stop token <|im_end|> in the RL checkpoint
  CK=$(ls -d out/idea1/rl_$1/debug_*/saved_models/step_00200 2>/dev/null | head -1)
  [ -n "$CK" ] || { echo "seed2: rl_$1 has no step-200 model, stopping $(date)" | tee -a $LOG; exit 1; }
  cp out/idea1/sft/tokenizer_config.json out/idea1/sft/generation_config.json $CK/
  python3 -c "import json; p='$CK/config.json'; d=json.load(open(p)); d['eos_token_id']=151645; json.dump(d,open(p,'w'),indent=2)"
}
echo "seed2: start RL B2 on 2,3 + judge 5 $(date)" | tee -a $LOG
RUN=B TAG=2 GPUS=2,3 JUDGE_GPU=5 scripts/ttk/rl.sh
fix_eos B2; sleep 30
echo "seed2: eval B2 $(date)" | tee -a $LOG
GEN_GPU=2,3 JUDGE_GPU=5 MODELS=B2 scripts/ttk/eval.sh
echo "seed2: start RL A2 on 2,3 $(date)" | tee -a $LOG
RUN=A TAG=2 GPUS=2,3 scripts/ttk/rl.sh
fix_eos A2; sleep 30
echo "seed2: eval A2 $(date)" | tee -a $LOG
GEN_GPU=2,3 JUDGE_GPU=5 MODELS=A2 scripts/ttk/eval.sh
sed -n '/## Text/,/## Go/p' out/idea1/eval.md | tee -a $LOG
echo "seed2: all done $(date)" | tee -a $LOG
