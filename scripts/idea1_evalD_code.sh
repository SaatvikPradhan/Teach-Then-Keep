#!/bin/bash
# Dec 6: run D's code answers failed (OOM on GPU 3). After the text eval ends and its judge stops, generate the code
# answers on GPU 6 alone (no judge needed: code labels come from AST rules), then rebuild out/idea1/eval.md.
cd /data/szp6118/Multitudes
L=out/idea1/queue_evalD.log
while pgrep -f idea1_evalD_restart.sh >/dev/null; do sleep 20; done
while tmux has-session -t saatvik-idea1eval-srv 2>/dev/null; do sleep 10; done; sleep 20
echo "eval D code: generating code answers on GPU 6 $(date)" | tee -a $L
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache VLLM_PROCESS_NAME_PREFIX=Saatvik
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
python /data/szp6118/Multitudes/src/idea1/eval_idea1.py run --models D --gpu 6 2>&1 | tee -a /data/szp6118/Multitudes/out/idea1/eval.log
echo "eval D code: done, GPU 6 free $(date)" | tee -a /data/szp6118/Multitudes/$L
