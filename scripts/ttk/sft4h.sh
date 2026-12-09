#!/usr/bin/env bash
# Teammate check (Dec 7): SFT on the 317 four-strategy problems (sft4h) vs a size-matched random subset (sftrand),
# same settings as the full SFT, then the usual text eval (MATH-500 plain + hints, hint-blind judge).
# Runs from gpuq with 2 GPUs ($GPU = "a,b"): SFT on both, then generation on a, judge on b.
# Report: out/idea1/sft4h_eval.md (all models in out/idea1/eval, incl. full sft). Log out/idea1/sft4h.log.
#   gpuq add --name saatvik-sft4h --ngpu 2 --cwd /data/szp6118/Multitudes -- scripts/ttk/sft4h.sh
set -e
cd /data/szp6118/Multitudes
G=${GPU:-$CUDA_VISIBLE_DEVICES}
GA=${G%%,*}; GB=${G##*,}
LOG=out/idea1/sft4h.log
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=/data/szp6118/hf_cache
echo "sft4h: GPUs $G $(date)" | tee -a $LOG
python src/ttk/sft_subset.py 2>&1 | tee -a $LOG
for M in sft4h sftrand; do
  if [ ! -f out/idea1/$M/config.json ]; then
    echo "sft4h: training $M $(date)" | tee -a $LOG
    CUDA_VISIBLE_DEVICES=$G torchrun --nproc_per_node 2 --master_port 29541 src/ttk/sft.py \
      --data data/idea1/$M.jsonl --out out/idea1/$M --epochs ${EPOCHS:-2} 2>&1 | grep -vE "Loading weights|it/s\]" | tee -a $LOG
  fi
done
GA=${GEN_GPU:-$GA}; GB=${JUDGE_GPU:-$GB}
echo "sft4h: eval on $GA (gen) + $GB (judge) $(date)" | tee -a $LOG
unset CUDA_VISIBLE_DEVICES
EVAL_KINDS=text EVAL_REPORT=/data/szp6118/Multitudes/out/idea1/sft4h_eval.md GEN_GPU=$GA JUDGE_GPU=$GB MODELS=sft4h,sftrand \
  scripts/ttk/eval.sh
echo "sft4h: done $(date)" | tee -a $LOG
