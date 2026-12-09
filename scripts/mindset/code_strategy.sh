#!/usr/bin/env bash
# Dec 2 (Idea 2, measure only): MATH-500 solved as Python programs by the base model and the step-200 models, the
# programs run in a sandbox, and the correct ones labeled by strategy from their code (src/mindset/code_strategy.py).
# 9 generation jobs (5 plain, 4 hints), split over the GPUs in $GPUS (default 1,4; never GPU 0). No judge needed.
# ~1-1.5 h on 2 GPUs. Report: out/stage2/code_strategy.md.
#   tmux new -d -s saatvik-code /data/szp6118/Multitudes/scripts/mindset/code_strategy.sh     (log out/stage2/code_strategy.log)
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export VLLM_PROCESS_NAME_PREFIX=Saatvik
GPUS=${GPUS:-1,4}
python /data/szp6118/Multitudes/src/mindset/code_strategy.py queue --gpus $GPUS "$@" 2>&1 | tee -a /data/szp6118/Multitudes/out/stage2/code_strategy.log
