#!/usr/bin/env bash
# Idea 1 queue (Dec 5): wait for RL run B (tmux saatvik-idea1-B, which also stops run B's judge), then evaluate run B's
# step-200 model like run A (scripts/idea1_eval.sh MODELS=B; generation on $GEN, judge on $JUDGE). Log out/idea1/queue_evalB.log.
#   tmux new -d -s saatvik-idea1-evalB "env GEN=2,3 JUDGE=6 /data/szp6118/Multitudes/scripts/idea1_after_B.sh"
GEN=${GEN:-2,3}
JUDGE=${JUDGE:-6}
cd /data/szp6118/Multitudes
LOG=out/idea1/queue_evalB.log
echo "eval B: waiting for run B (tmux saatvik-idea1-B) $(date)" | tee -a $LOG
while tmux has-session -t saatvik-idea1-B 2>/dev/null; do sleep 60; done
CK=$(ls -d out/idea1/rl_B/debug_*/saved_models/step_00200 2>/dev/null | head -1)
[ -n "$CK" ] || { echo "eval B: run B has no step-200 model, stopping $(date)" | tee -a $LOG; exit 1; }
# keep the SFT model's stop token <|im_end|> (as for run A in idea1_after_A.sh)
cp out/idea1/sft/tokenizer_config.json out/idea1/sft/generation_config.json $CK/
python3 -c "
import json; p='$CK/config.json'; d=json.load(open(p)); d['eos_token_id']=151645; json.dump(d,open(p,'w'),indent=2)"
while tmux has-session -t saatvik-idea1-judge 2>/dev/null; do sleep 10; done; sleep 20   # run B's judge gone, GPU free
echo "eval B: evaluating run B on GPUs $GEN (gen) + $JUDGE (judge) $(date)" | tee -a $LOG
GEN_GPU=$GEN JUDGE_GPU=$JUDGE MODELS=B scripts/idea1_eval.sh
sed -n '/## Text/,/## Go/p' out/idea1/eval.md | tee -a $LOG
echo "eval B: done $(date)" | tee -a $LOG
