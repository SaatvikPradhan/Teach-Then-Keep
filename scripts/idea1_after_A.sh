#!/usr/bin/env bash
# Idea 1 queue (Dec 4): wait for RL run A (tmux saatvik-idea1-A) to end, then
#   1. evaluate run A's step-200 model (scripts/idea1_eval.sh MODELS=A; generation on $GEN, judge on $JUDGE; $SPARE also generates)
#   2. RL run B on $GEN,$SPARE (training) + $JUDGE (judge)        (scripts/idea1_rl.sh RUN=B)
# Log out/idea1/queue_B.log.
#   tmux new -d -s saatvik-idea1-B "env GEN=2 SPARE=3 JUDGE=6 /data/szp6118/Multitudes/scripts/idea1_after_A.sh"
GEN=${GEN:-2}
SPARE=${SPARE:-3}
JUDGE=${JUDGE:-6}
EVAL_GEN=${EVAL_GEN:-$GEN,$SPARE}   # Dec 4: eval generates on 2 GPUs (+ judge = 3)
cd /data/szp6118/Multitudes
LOG=out/idea1/queue_B.log
echo "queue B: waiting for run A (tmux saatvik-idea1-A) $(date)" | tee -a $LOG
while tmux has-session -t saatvik-idea1-A 2>/dev/null; do sleep 60; done
CK=$(ls -d out/idea1/rl_A/debug_*/saved_models/step_00200 2>/dev/null | head -1)
[ -n "$CK" ] || { echo "queue B: run A has no step-200 model, stopping $(date)" | tee -a $LOG; exit 1; }
# the SFT model stops at <|im_end|> (src/idea1/sft.py); make sure the RL checkpoint keeps that
cp out/idea1/sft/tokenizer_config.json out/idea1/sft/generation_config.json $CK/   # same tokenizer, eos <|im_end|>
python3 -c "
import json; p='$CK/config.json'; d=json.load(open(p)); d['eos_token_id']=151645; json.dump(d,open(p,'w'),indent=2)"
echo "queue B: run A done; evaluating it on GPUs $EVAL_GEN (gen) + $JUDGE (judge) $(date)" | tee -a $LOG
GEN_GPU=$EVAL_GEN JUDGE_GPU=$JUDGE MODELS=A scripts/idea1_eval.sh
sed -n '/## Text/,/## Go/p' out/idea1/eval.md | tee -a $LOG
sleep 20
echo "queue B: starting run B on GPUs $GEN,$SPARE + judge $JUDGE $(date)" | tee -a $LOG
RUN=B GPUS=$GEN,$SPARE JUDGE_GPU=$JUDGE scripts/idea1_rl.sh
echo "queue B: run B ended $(date)" | tee -a $LOG
