#!/usr/bin/env bash
# Dec 7: two ablations from SFT, after the second seed (tmux saatvik-seed2) ends, on GPUs 2,3 (+5 for the judge).
#   1. RUN=N  SFT -> novelty reward, NO hints (DARLING / Poly-EPO style), lambda 2, hint-blind judge   ~22 h + eval ~4 h
#   2. RUN=C  SFT -> 4 hints, NO novelty (lambda 0)                                                    ~13 h + eval ~4 h
# Keepers hold 2,3,5 from now on, so nothing else grabs them in the gap between the chains.
#   tmux new -d -s saatvik-abl "/data/szp6118/Multitudes/scripts/ttk/ablations.sh"
cd /data/szp6118/Multitudes
LOG=out/idea1/ablations.log
PY=/data/szp6118/conda-envs/oat/bin/python
for G in 2 3 5; do
  CUDA_VISIBLE_DEVICES=$G $PY -c "
import setproctitle, subprocess, time, torch
setproctitle.setproctitle('Saatvik-idea1-ablation')
x = torch.empty(64 * 2**20, dtype=torch.uint8, device='cuda')
while subprocess.run(['tmux', 'has-session', '-t', 'saatvik-abl'], capture_output=True).returncode == 0:
    time.sleep(10)
" &
done
fix_eos() {
  CK=$(ls -d out/idea1/rl_$1/debug_*/saved_models/step_00200 2>/dev/null | head -1)
  [ -n "$CK" ] || { echo "abl: rl_$1 has no step-200 model, stopping $(date)" | tee -a $LOG; exit 1; }
  cp out/idea1/sft/tokenizer_config.json out/idea1/sft/generation_config.json $CK/
  python3 -c "import json; p='$CK/config.json'; d=json.load(open(p)); d['eos_token_id']=151645; json.dump(d,open(p,'w'),indent=2)"
}
echo "abl: waiting for the second seed (tmux saatvik-seed2) $(date)" | tee -a $LOG
while tmux has-session -t saatvik-seed2 2>/dev/null; do sleep 60; done
sleep 30
echo "abl: start RL N (no hints, novelty) on 2,3 + judge 5 $(date)" | tee -a $LOG
RUN=N GPUS=2,3 JUDGE_GPU=5 scripts/ttk/rl.sh
fix_eos N; sleep 30
echo "abl: eval N $(date)" | tee -a $LOG
GEN_GPU=2,3 JUDGE_GPU=5 MODELS=N scripts/ttk/eval.sh
echo "abl: start RL C (hints, no novelty) on 2,3 $(date)" | tee -a $LOG
RUN=C GPUS=2,3 scripts/ttk/rl.sh
fix_eos C; sleep 30
echo "abl: eval C $(date)" | tee -a $LOG
GEN_GPU=2,3 JUDGE_GPU=5 MODELS=C scripts/ttk/eval.sh
sed -n '/## Text/,/## Go/p' out/idea1/eval.md | tee -a $LOG
echo "abl: all done $(date)" | tee -a $LOG
