"""Shared by every script. The raw Beyond Accuracy release lives in data/beyond_accuracy/ (Kaggle download, not
committed); 00_prepare.py turns it into data/processed/*.jsonl, and every later script reads only those."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "beyond_accuracy"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "out"
# asks "in what interval" with the answer choices removed, so no single answer is right; generated, never scored
ILL_POSED = {"2017AMC12A15"}


def name_process(tag):
    """Show up as Saatvik-<tag> (vLLM workers as Saatvik::...) in nvidia-smi on the shared machine. Called first by
    every GPU script, so it also turns off vLLM's FlashInfer sampler, whose JIT build fails on this machine."""
    os.environ.setdefault("VLLM_PROCESS_NAME_PREFIX", "Saatvik")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    import setproctitle
    setproctitle.setproctitle(f"Saatvik-{tag}")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
