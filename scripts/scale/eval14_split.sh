#!/usr/bin/env bash
# Dec 12 ~11:30 PM (user OK): speed up the 14B SFT check by generating the plain answers on GPU 3 in parallel.
#   1. wait for the 1.5B preview labels (tmux saatvik-optc15) to finish
#   2. stop the eval_idea1 parent of the 14B check (its GPU 2 generation of sft14_text_hints keeps running) + the judge
#   3. generate sft14_text_plain on GPU 3
#   4. when both files exist and no generation is running: judge on GPU 3 + labels + report (out/scale/eval.md)
cd /data/szp6118/Multitudes
LOG=out/scale/run14.log
EV=$PWD/out/scale/eval
until ! tmux has-session -t saatvik-optc15 2>/dev/null; do sleep 30; done
kill 2974762 ; sleep 5   # Saatvik-idea1-eval of the 14B check (proctitle hides argv)
tmux kill-session -t saatvik-idea1eval-srv 2>/dev/null; sleep 30
echo "run14 (split): plain generation on GPU 3, hints continue on GPU 2 $(date)" | tee -a $LOG
cd /data/szp6118/understand-r1-zero
env CUDA_VISIBLE_DEVICES=3 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_PROCESS_NAME_PREFIX=Saatvik HF_HOME=/data/szp6118/hf_cache \
  PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src LD_LIBRARY_PATH=/data/szp6118/conda-envs/oat/lib \
  /data/szp6118/conda-envs/oat/bin/python /data/szp6118/Multitudes/src/mindset/ckpt_eval.py gen \
  --model /data/szp6118/Multitudes/out/scale/sft14 --mode plain --out $EV/sft14_text_plain.jsonl > /data/szp6118/Multitudes/out/scale/gen_plain14.log 2>&1
cd /data/szp6118/Multitudes
until [ -f $EV/sft14_text_hints.jsonl ] && ! pgrep -f 'Saatvik-ckpteval' > /dev/null; do sleep 60; done
echo "run14 (split): both generations done, labeling $(date)" | tee -a $LOG
env GEN_GPU=2 JUDGE_GPU=3 MODELS=base14,sft14 EVAL_KINDS=text EVAL_DIR=$EV EVAL_REPORT=$PWD/out/scale/eval.md \
  scripts/ttk/eval.sh 2>&1 | tee -a $LOG
echo "run14 (split): done, GPUs 2,3 free $(date)" | tee -a $LOG
