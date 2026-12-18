#!/usr/bin/env bash
# Dec 15: second seed of one no-judge run (RUN=A fine-tune + GRPO, or RUN=C hints only) on ONE GPU, then its MATH-500
# answers on the same GPU. Started by the GPU queue, which sets $GPU:
#   gpuq add --name ttk-A2 --cwd /data/szp6118/Multitudes -- "RUN=A scripts/ttk/seed2_one.sh"
# 1. scripts/ttk/rl.sh with TAG=2 -> out/idea1/rl_<RUN>2 (log out/idea1/rl_<RUN>2.log)          ~25 h on one GPU
# 2. text and code answers, plain and hints -> out/idea1/eval/<RUN>2_*.jsonl (graded, not labeled)   ~1 h
# Strategy labels come afterwards (GPT judge); eval_idea1.py picks these files up as model <RUN>2.
RUN=${RUN:?set RUN=A or C}; GPU=${GPU:?set GPU}
[[ "$RUN" =~ ^(A|C)$ ]] || { echo "RUN=$RUN needs a judge, use rl.sh"; exit 1; }
cd /data/szp6118/Multitudes
M=${RUN}2
ckpt() { ls -td out/idea1/rl_$M/debug_*/saved_models/step_00200 2>/dev/null | head -1; }
if [ -z "$(ckpt)" ]; then
  RUN=$RUN TAG=2 GPUS=$GPU scripts/ttk/rl.sh > /dev/null 2>&1
  [ -n "$(ckpt)" ] || { echo "$M: no step-200 model, see out/idea1/rl_$M.log $(date)"; exit 1; }
fi
CK=$PWD/$(ckpt); EV=$PWD/out/idea1/eval; SRC=$PWD/src
echo "$M trained: $CK $(date)"
sleep 30
export CUDA_VISIBLE_DEVICES=$GPU VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_PROCESS_NAME_PREFIX=Saatvik HF_HOME=/data/szp6118/hf_cache
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH PYTHONPATH=/data/szp6118/understand-r1-zero:$SRC
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
cd /data/szp6118/understand-r1-zero
fail=0
for job in "text plain ckpt_eval" "text hints ckpt_eval" "code plain code_strategy" "code hints code_strategy"; do
  set -- $job; out=$EV/${M}_$1_$2.jsonl
  [ -s $out ] && continue
  python $SRC/mindset/$3.py gen --model $CK --mode $2 --out $out || { echo "!! $M $1 $2 failed $(date)"; fail=1; }
done
echo "$M done (GPU $GPU free) $(date)"
exit $fail
