#!/usr/bin/env bash
# Idea 1 evaluation (Dec 3): judge (Qwen3.5-27B, hint-blind prompt) on $JUDGE_GPU port 8423, generation on $GEN_GPU,
# then src/ttk/eval_idea1.py run --models $MODELS; stops the judge at the end. Report out/idea1/eval.md.
#   tag check after SFT (~3-4 h; base and GRPO reuse Stage 2 answers, only re-judged):
#     tmux new -d -s saatvik-idea1eval "env GEN_GPU=4 JUDGE_GPU=3 MODELS=base,grpo,sft /data/szp6118/Multitudes/scripts/ttk/eval.sh"
#   after RL: MODELS=A,B   (or A@100,B@100 for step 100)
GEN_GPU=${GEN_GPU:-4}
JUDGE_GPU=${JUDGE_GPU:-3}
MODELS=${MODELS:-base,grpo,sft}
cd /data/szp6118/Multitudes
mkdir -p out/idea1/eval
LOG=out/idea1/eval.log
JUDGE=http://localhost:8423/v1
STARTED=0
if ! curl -s -m 5 $JUDGE/models > /dev/null; then
  tmux new -d -s saatvik-idea1eval-srv "GPU=$JUDGE_GPU PORT=8423 scripts/measure/judge_server.sh 2>&1 | tee out/idea1/eval_server.log"
  STARTED=1
  echo "idea1 eval: judge starting on GPU $JUDGE_GPU $(date)" | tee -a $LOG
  for i in $(seq 1 90); do curl -s -m 5 $JUDGE/models > /dev/null && break; sleep 20; done
  curl -s -m 5 $JUDGE/models > /dev/null || { echo "judge did not come up $(date)" | tee -a $LOG; tmux kill-session -t saatvik-idea1eval-srv; exit 1; }
fi
echo "idea1 eval: models $MODELS, generation GPU $GEN_GPU $(date)" | tee -a $LOG
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache VLLM_PROCESS_NAME_PREFIX=Saatvik
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
JUDGE_URL=$JUDGE python /data/szp6118/Multitudes/src/ttk/eval_idea1.py run --models $MODELS --gpu $GEN_GPU 2>&1 | tee -a /data/szp6118/Multitudes/$LOG
(( STARTED )) && tmux kill-session -t saatvik-idea1eval-srv
echo "idea1 eval: done (GPUs $GEN_GPU, $JUDGE_GPU free) $(date)" | tee -a /data/szp6118/Multitudes/$LOG
