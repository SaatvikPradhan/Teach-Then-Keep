#!/usr/bin/env bash
# Phase 1 strategy-type judge (Qwen3.5-27B, thinking off), OpenAI-compatible, same settings as scripts/measure/judge_server.sh
# but on its own port so it never collides with Saatvik's judges (8417-8419).
#   GPU=1 PORT=8431 tmux new -d -s seungkyu-judge scripts/phase1/judge.sh
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=/data/sjl6932/hf_cache VLLM_USE_FLASHINFER_SAMPLER=0 \
  VLLM_PROCESS_NAME_PREFIX=Seungkyu CUDA_VISIBLE_DEVICES=${GPU:-1}
exec python -c "import setproctitle, sys; setproctitle.setproctitle('Seungkyu-judge-server'); sys.argv=['vllm','serve']+sys.argv[1:]; from vllm.entrypoints.cli.main import main; main()" \
  /data/szp6118/hf_cache/Qwen3.5-27B --served-model-name judge --port ${PORT:-8431} --language-model-only \
  --max-model-len 16384 --gpu-memory-utilization 0.9 --enable-prefix-caching --max-num-batched-tokens 16384 --max-num-seqs 256 \
  --default-chat-template-kwargs '{"enable_thinking": false}'
