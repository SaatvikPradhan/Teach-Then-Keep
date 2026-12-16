#!/usr/bin/env bash
# Option C preview at 1.5B (Dec 12): does SFT on the 21-type data (data/optc/sft.jsonl) give more variety than the
# old 4-strategy SFT (out/idea1/sft)?
#   1. full SFT of Qwen2.5-Math-1.5B on $GPU                     -> out/scale/sftc15
#   2. MATH-500 text generation (plain + 4 fixed hints) on $GPU  -> out/idea1/eval/ (cached next to base/grpo/sft)
#   3. labels: waits for a judge on port 8423 (run14's SFT check starts it), then judges + report -> out/scale/eval15.md
# Log out/scale/optc15.log.
#   tmux new -d -s saatvik-optc15 "env GPU=5 /data/szp6118/Multitudes/scripts/scale/optc15.sh"
GPU=${GPU:-5}
cd /data/szp6118/Multitudes
LOG=out/scale/optc15.log
set -o pipefail
if [ ! -f out/scale/sftc15/config.json ]; then
  echo "optc15: 1/3 SFT on GPU $GPU $(date)" | tee -a $LOG
  CUDA_VISIBLE_DEVICES=$GPU HF_HOME=/data/szp6118/hf_cache /data/szp6118/conda-envs/cbd/bin/python src/ttk/sft.py \
    --data data/optc/sft.jsonl --out out/scale/sftc15 --tag optc15-sft 2>&1 | tee -a $LOG \
    || { echo "optc15: SFT failed $(date)" | tee -a $LOG; exit 1; }
fi
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache VLLM_PROCESS_NAME_PREFIX=Saatvik
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src LD_LIBRARY_PATH=/data/szp6118/conda-envs/oat/lib:$LD_LIBRARY_PATH
export EVAL_DIR=$PWD/out/idea1/eval EVAL_REPORT=$PWD/out/scale/eval15.md EVAL_KINDS=text
echo "optc15: 2/3 generation on GPU $GPU $(date)" | tee -a $LOG
for M in plain hints; do
  python -c "import sys; sys.path.insert(0,'src/ttk'); import eval_idea1 as e; e.generate('sftc15','text','$M',$GPU)" 2>&1 | tail -3 | tee -a $LOG \
    || { echo "optc15: generation failed $(date)" | tee -a $LOG; exit 1; }
done
echo "optc15: 3/3 waiting for judge on port 8423 $(date)" | tee -a $LOG
until curl -s -m 5 http://localhost:8423/v1/models > /dev/null; do sleep 60; done
JUDGE_URL=http://localhost:8423/v1 python src/ttk/eval_idea1.py run --models base,grpo,sft,sftc15 --gpu $GPU 2>&1 | tee -a $LOG
echo "optc15: done $(date)" | tee -a $LOG
