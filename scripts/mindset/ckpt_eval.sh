#!/usr/bin/env bash
# Stage 2 (t19): evaluate the main runs' checkpoints on MATH-500 as they are saved (src/mindset/ckpt_eval.py).
# Generation on GPU $EVAL_GPU (default 1); judging on the second judge (GPU 2, port 8418, tmux saatvik-judge2:
#   GPU=2 PORT=8418 scripts/measure/judge_server.sh) plus the training judge (8417) whenever no novelty run is training.
#   tmux new -d -s saatvik-ckpteval /data/szp6118/Multitudes/scripts/mindset/ckpt_eval.sh      (log out/stage2/ckpt_eval.log)
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export EVAL_GPU=${EVAL_GPU:-1}
python /data/szp6118/Multitudes/src/mindset/ckpt_eval.py ${1:-queue} "${@:2}" 2>&1 | tee -a /data/szp6118/Multitudes/out/stage2/ckpt_eval.log
