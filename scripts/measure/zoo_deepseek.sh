#!/usr/bin/env bash
# Nov 13: redo the DeepSeek-Math-7B pair from zoo.sh. transformers 5 loads DeepSeek's byte-level BPE tokenizer as a
# LlamaTokenizer, which drops every space ("Helloworld"), so the first run fed both models garbled prompts and decoded
# "Ġ" for spaces. Each model gets a local copy of its own tokenizer.json loaded as PreTrainedTokenizerFast instead
# (encode/decode roundtrip checked). zoo.sh labels the deepseek tags later, so it picks up these files.   ~25 min
#   tmux new -d -s saatvik-zoo-ds /data/szp6118/Multitudes/scripts/measure/zoo_deepseek.sh
set -o pipefail
cd "$(dirname "$0")/.."
export PATH=/data/szp6118/conda-envs/cbd/bin:$PATH HF_HOME=${HF_HOME:-/data/szp6118/hf_cache}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
exec > >(tee -a out/zoo_deepseek.log) 2>&1
echo "== $(date)  DeepSeek-Math redo on GPU $CUDA_VISIBLE_DEVICES"
python - <<'PY'
import json, os
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast
text = "Hello world,\n let's compute $\\frac{1}{2}$ now."
for repo, name in [("deepseek-ai/deepseek-math-7b-base", "deepseek-math-7b-base"),
                   ("hkust-nlp/DeepSeek-Math-7B-SimpleRL-Zoo", "deepseek-math-7b-simplerl")]:
    out = f"out/tokenizers/{name}"
    os.makedirs(out, exist_ok=True)
    tj = hf_hub_download(repo, "tokenizer.json")
    tok = PreTrainedTokenizerFast(tokenizer_file=tj, bos_token="<｜begin▁of▁sentence｜>", eos_token="<｜end▁of▁sentence｜>")
    assert tok.decode(tok.encode(text, add_special_tokens=False)) == text, repo
    tok.save_pretrained(out)
    from transformers import AutoTokenizer  # what vLLM will load
    again = AutoTokenizer.from_pretrained(out)
    assert again.decode(again.encode(text, add_special_tokens=False)) == text, (repo, type(again).__name__)
    print("tokenizer ok:", repo, "->", out, type(again).__name__)
PY
for spec in "deepseek-ai/deepseek-math-7b-base deepseek-math-7b-base" \
            "hkust-nlp/DeepSeek-Math-7B-SimpleRL-Zoo deepseek-math-7b-simplerl"; do
  read -r model tag <<< "$spec"
  echo "== $(date +%T)  generate $tag"
  python src/measure/02_generate.py --model "$model" --tag "$tag" --template qwen-boxed --max-tokens 3072 \
    --tokenizer "out/tokenizers/$tag" > "out/generations/$tag.log" 2>&1 || echo "!! $tag failed: see out/generations/$tag.log"
  grep -E "^all|truncated" "out/generations/$tag.txt" | sed "s/^/   $tag: /"
done
echo "== $(date)  DeepSeek redo done"
