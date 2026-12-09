#!/usr/bin/env bash
# The strategy-type judge (Qwen3.5-27B, text only, thinking off) as an OpenAI-compatible server, for the novelty reward
# inside RL (roadmap t17-t18).   GPU=7 PORT=8417 scripts/measure/judge_server.sh   (tmux saatvik-judge)
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=/data/szp6118/hf_cache VLLM_USE_FLASHINFER_SAMPLER=0 \
  VLLM_PROCESS_NAME_PREFIX=Saatvik CUDA_VISIBLE_DEVICES=${GPU:-7}
exec python -c "import setproctitle, sys; setproctitle.setproctitle('Saatvik-judge-server'); sys.argv=['vllm','serve']+sys.argv[1:]; from vllm.entrypoints.cli.main import main; main()" \
  /data/szp6118/hf_cache/Qwen3.5-27B --served-model-name judge --port ${PORT:-8417} --language-model-only \
  --max-model-len 16384 --gpu-memory-utilization 0.9 --enable-prefix-caching \
  --default-chat-template-kwargs '{"enable_thinking": false}'
