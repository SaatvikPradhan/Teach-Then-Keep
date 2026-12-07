#!/bin/bash
# Dec 7: E1 (teammate's GRPO + KL) lost its plain-text and code-hints answers (generation failed). Redo them on GPU 6
# after run D's code step: generate, then start the judge on the same GPU and label. A keeper (scripts/idea1_keep6.sh
# pattern) holds GPU 6 the whole time. E1's checkpoint is linked at out/idea1/rl_E1; its finished files were copied in.
cd /data/szp6118/Multitudes
L=out/idea1/queue_evalE1.log
while tmux has-session -t saatvik-idea1-evalDcode 2>/dev/null; do sleep 15; done
echo "E1: generating plain text + code-hints answers on GPU 6 $(date)" | tee -a $L
cd /data/szp6118/understand-r1-zero
export PATH=/data/szp6118/conda-envs/oat/bin:$PATH HF_HOME=/data/szp6118/hf_cache VLLM_PROCESS_NAME_PREFIX=Saatvik
export PYTHONPATH=/data/szp6118/understand-r1-zero:/data/szp6118/Multitudes/src
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
python -c "
import sys; sys.path.insert(0, '/data/szp6118/Multitudes/src/idea1'); sys.argv=['x']
import eval_idea1 as e
e.generate('E1', 'text', 'plain', 6)
e.generate('E1', 'code', 'hints', 6)
" 2>&1 | tee -a /data/szp6118/Multitudes/$L
cd /data/szp6118/Multitudes
echo "E1: starting judge on GPU 6 $(date)" | tee -a $L
tmux new -d -s saatvik-idea1eval-srv "GPU=6 PORT=8423 scripts/judge_server.sh 2>&1 | tee out/idea1/eval_server.log"
until curl -s -m 5 http://localhost:8423/v1/models >/dev/null; do sleep 15; done
cd /data/szp6118/understand-r1-zero
JUDGE_URL=http://localhost:8423/v1 python /data/szp6118/Multitudes/src/idea1/eval_idea1.py run --models E1 --gpu 6 2>&1 | tee -a /data/szp6118/Multitudes/$L
tmux kill-session -t saatvik-idea1eval-srv
echo "E1: done, eval.md rebuilt, GPU 6 free $(date)" | tee -a /data/szp6118/Multitudes/$L
