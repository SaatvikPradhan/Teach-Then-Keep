"""Dec 12: merge a LoRA checkpoint (adapter_config.json + adapter weights, as Oat or src/ttk/sft.py save it) into its base
model and save a full bf16 model that vLLM loads: <ckpt>_merged/. The tokenizer and config files come from the
adapter's own folder when present (Oat saves them), else from the base.
  python src/scale/merge_lora.py <ckpt dir> [--base <model dir>]"""
import argparse
import json
import os
import shutil

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--base", default=None)
    a = ap.parse_args()
    import setproctitle
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    setproctitle.setproctitle("Saatvik-merge-lora")
    base = a.base or json.load(open(os.path.join(a.ckpt, "adapter_config.json")))["base_model_name_or_path"]
    out = a.ckpt.rstrip("/") + "_merged"
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, a.ckpt).merge_and_unload()
    model.save_pretrained(out)
    for f in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
              "merges.txt", "special_tokens_map.json", "added_tokens.json"):
        src = os.path.join(base, f)  # the base's files: transformers 5 writes ones the oat env can't read (sft.py)
        if os.path.exists(src):
            shutil.copy(src, out)
    print(f"merged {a.ckpt} + {base} -> {out}", flush=True)
