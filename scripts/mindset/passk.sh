#!/usr/bin/env bash
# Stage 2 (t21), Nov 28: pass@k (MATH-500 + AIME, 128 samples) for base, plain GRPO, full λ 0.5, full λ 2 at step 200.
# Runs each task on whichever GPU in PASSK_GPUS (default 4,1) is free, adding the second as soon as it frees up.
#   tmux new -d -s saatvik-passk /data/szp6118/Multitudes/scripts/mindset/passk.sh      (log out/stage2/passk.log)
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export PASSK_GPUS=${PASSK_GPUS:-4,1}
python /data/szp6118/Multitudes/src/mindset/passk.py ${1:-queue} "${@:2}" 2>&1 | tee -a /data/szp6118/Multitudes/out/stage2/passk.log
