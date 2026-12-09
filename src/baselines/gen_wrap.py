"""Run Saatvik's generation scripts (src/mindset/ckpt_eval.py or code_strategy.py) unchanged, but with our own process
titles, so `ps`/nvidia-smi never show our jobs under his name.
  python src/baselines/gen_wrap.py /data/szp6118/Multitudes/src/mindset/ckpt_eval.py gen --model M --mode plain --out F"""
import runpy
import sys
import types

import setproctitle as _spt

stub = types.ModuleType("setproctitle")
stub.__dict__.update(_spt.__dict__)
stub.setproctitle = lambda t: _spt.setproctitle(t.replace("Saatvik", "Seungkyu"))
sys.modules["setproctitle"] = stub

script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
