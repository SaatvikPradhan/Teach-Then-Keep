#!/bin/bash
# pass@256 (Dec 7): seeds 4-15 (x16 samples) for base,B,grpo,A,sft; 4 GPU workers share one job list via mkdir locks.
# usage: scripts/ttk/passk256.sh GPU [WAIT_TMUX]   (WAIT_TMUX: start jobs only after that tmux session ends)
cd /data/szp6118/Multitudes
GPU=$1; WAIT=$2
L=out/idea1/passk/gen.log; D=out/idea1/passk; PY=/data/szp6118/conda-envs/oat/bin/python
CUDA_VISIBLE_DEVICES=$GPU $PY -c "import setproctitle,time,torch; setproctitle.setproctitle('Saatvik-passk256-keep$GPU'); x=torch.zeros(1,device='cuda'); time.sleep(10**6)" &
KEEP=$!
if [ -n "$WAIT" ]; then while tmux has-session -t $WAIT 2>/dev/null; do sleep 20; done; fi
sleep 20
for S in 4 5 6 7 8 9 10 11 12 13 14 15; do
  for M in B A grpo sft base; do
    OUT=$D/${M}_plain_seed$S.jsonl
    [ -f $OUT ] && continue
    mkdir $D/lock_${M}_$S 2>/dev/null || continue
    P=$($PY -c "import sys; sys.path.insert(0,'src/ttk'); import eval_idea1 as e; print(e.model_path('$M'))" 2>/dev/null | tail -1)
    echo "GPU $GPU: $M seed $S start $(date)" >> $L
    (cd /data/szp6118/understand-r1-zero && CUDA_VISIBLE_DEVICES=$GPU VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_PROCESS_NAME_PREFIX=Saatvik \
      PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src \
      $PY /data/szp6118/Multitudes/src/mindset/ckpt_eval.py gen --model $P --mode plain --seed $S --out /data/szp6118/Multitudes/$OUT) \
      >> $D/gen256_gpu$GPU.log 2>&1 || echo "GPU $GPU: $M seed $S FAILED $(date)" >> $L
  done
done
kill $KEEP
echo "GPU $GPU: pass@256 worker done, GPU free $(date)" >> $L
