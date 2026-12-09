#!/bin/bash
# pass@k (Dec 7): 48 extra plain samples per problem (seeds 1-3 x 16) for one GPU's models; with seed 0 -> 64.
# usage: scripts/ttk/passk.sh GPU MODEL...
cd /data/szp6118/Multitudes
GPU=$1; shift
L=out/idea1/passk/gen.log
PY=/data/szp6118/conda-envs/oat/bin/python
# keeper so the ESPO scheduler never sees this GPU empty between jobs
CUDA_VISIBLE_DEVICES=$GPU $PY -c "import setproctitle,time,torch; setproctitle.setproctitle('Saatvik-passk-keep$GPU'); x=torch.zeros(1,device='cuda'); time.sleep(10**6)" &
KEEP=$!
sleep 20
for M in "$@"; do
  P=$($PY -c "import sys; sys.path.insert(0,'src/ttk'); import eval_idea1 as e; print(e.model_path('$M'))" 2>/dev/null | tail -1)
  for S in 1 2 3; do
    OUT=out/idea1/passk/${M}_plain_seed$S.jsonl
    [ -f $OUT ] && continue
    echo "GPU $GPU: $M seed $S start $(date)" >> $L
    (cd /data/szp6118/understand-r1-zero && CUDA_VISIBLE_DEVICES=$GPU VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_PROCESS_NAME_PREFIX=Saatvik \
      PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src \
      $PY /data/szp6118/Multitudes/src/mindset/ckpt_eval.py gen --model $P --mode plain --seed $S --out /data/szp6118/Multitudes/$OUT) \
      >> out/idea1/passk/gen_gpu$GPU.log 2>&1 || echo "GPU $GPU: $M seed $S FAILED $(date)" >> $L
  done
done
kill $KEEP
echo "GPU $GPU: all done, GPU free $(date)" >> $L
