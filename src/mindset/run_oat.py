"""Run an Oat training script (default: Oat-Zero's train_zero_math.py) on the GPUs in CUDA_VISIBLE_DEVICES.

Oat starts each actor and learner as its own process with CUDA_VISIBLE_DEVICES set to 0..gpus-1, which replaces the
parent's setting, so on a shared machine `CUDA_VISIBLE_DEVICES=5,6,7 ... --gpus 3` lands on GPUs 0-2 (it did, Nov 22,
and ran out of memory next to our own Stage 1 jobs). This wrapper maps Oat's indices through the parent's list
before launching: index i -> the i-th GPU in CUDA_VISIBLE_DEVICES.

    CUDA_VISIBLE_DEVICES=5,6,7 python src/mindset/run_oat.py [--script path/to/train.py] <train script args>"""
import os
import runpy
import sys
import types

# A queued run can be held from outside: the file out/stage2/hold/<SAATVIK_TAG> makes it exit at once without
# starting (used Nov 23 to move the queued main runs from GPUs 4-6 to 5-6 without touching the loop running them).
_tag = os.environ.get("SAATVIK_TAG", "")
if _tag and os.path.exists(f"/data/szp6118/Multitudes/out/stage2/hold/{_tag}"):
    print(f"[run_oat] {_tag} is on hold (out/stage2/hold/{_tag}), not starting", flush=True)
    sys.exit(3)

script = "/data/szp6118/understand-r1-zero/train_zero_math.py"
if len(sys.argv) > 2 and sys.argv[1] == "--script":
    script = sys.argv[2]
    del sys.argv[1:3]

import oat.interface as oi  # noqa: E402

visible = os.environ.get("CUDA_VISIBLE_DEVICES")
if visible:
    phys = [g.strip() for g in visible.split(",")]
    orig = oi.local_multi_processing

    def python_process(env=None, **kw):
        env = dict(env or {})
        if "CUDA_VISIBLE_DEVICES" in env:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(phys[int(i)] for i in env["CUDA_VISIBLE_DEVICES"].split(","))
            print(f"[run_oat] process on physical GPUs {env['CUDA_VISIBLE_DEVICES']}", flush=True)
        return orig.PythonProcess(env=env, **kw)

    shim = types.ModuleType("local_multi_processing_shim")
    shim.__dict__.update(orig.__dict__)
    shim.PythonProcess = python_process
    oi.local_multi_processing = shim

sys.path.insert(0, os.path.dirname(script))
sys.argv[0] = script
runpy.run_path(script, run_name="__main__")
