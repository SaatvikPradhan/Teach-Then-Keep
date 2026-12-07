#!/usr/bin/env bash
# Idea 1, step 3 (Dec 3): build the SFT set from out/idea1/judged.jsonl, then fine-tune the 1.5B base on $GPUS
# (one GPU, or two with torchrun: ~half the time). Output out/idea1/sft/ (log out/idea1/sft.log).
#   tmux new -d -s saatvik-idea1sft "env GPUS=3 /data/szp6118/Multitudes/scripts/idea1_sft.sh"
GPUS=${GPUS:-3}
cd /data/szp6118/Multitudes
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=/data/szp6118/hf_cache
LOG=out/idea1/sft.log
echo "idea1 sft: building the SFT set $(date)" | tee -a $LOG
python src/idea1/build_sft.py "$@" 2>&1 | tee -a $LOG
NG=$(echo $GPUS | tr ',' '\n' | wc -l)
echo "idea1 sft: training on GPUs $GPUS $(date)" | tee -a $LOG
if (( NG > 1 )); then
  CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node $NG --master_port 29531 src/idea1/sft.py 2>&1 | tee -a $LOG
else
  CUDA_VISIBLE_DEVICES=$GPUS python src/idea1/sft.py 2>&1 | tee -a $LOG
fi
echo "idea1 sft: done (GPUs $GPUS free) $(date)" | tee -a $LOG
