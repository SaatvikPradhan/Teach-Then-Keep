"""E0: mix the weights of the Idea 1 SFT model and Idea 1 run A (SFT -> plain GRPO, step 200), no training.

theta(a) = (1 - a) * theta_SFT + a * theta_A, for a in --alphas (0 = SFT, 1 = run A, both already exist).
Writes out/keepdiv/mix_a{25,50,75}/ as bf16 HF models (config and tokenizer copied from run A's step dir).
CPU only.
  /data/szp6118/conda-envs/oat/bin/python src/baselines/mix.py"""
import argparse
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
SFT = Path("/data/szp6118/Multitudes/out/idea1/sft")
RUN_A = Path("/data/szp6118/Multitudes/out/idea1/rl_A/debug_1203T23:47:32/saved_models/step_00200")


def sround(x, gen):
    """fp32 -> bf16 with stochastic rounding. RL moves weights by about one bf16 step (Dec 5: 20% of weights differ
    between SFT and run A, 65% of those by 1 ulp), so round-to-nearest would snap a 0.25 mix back onto the SFT weights;
    rounding up with probability = the fractional part keeps E[weight] = the mix."""
    bits = x.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, generator=gen, dtype=torch.int32)
    out = ((bits + noise) & ~0xFFFF).view(torch.float32)  # same sign-magnitude trick for negatives
    return out.to(torch.bfloat16).contiguous()  # exact: the low 16 bits are zero


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", default="0.25,0.5,0.75")
    ap.add_argument("--out", default=str(ROOT / "out/keepdiv"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sft, rl = load_file(SFT / "model.safetensors"), load_file(RUN_A / "model.safetensors")
    assert sft.keys() == rl.keys(), set(sft) ^ set(rl)
    for k in sft:
        assert sft[k].shape == rl[k].shape, k
    for alpha in map(float, a.alphas.split(",")):
        out = Path(a.out) / f"mix_a{round(alpha * 100):02d}"
        if (out / "model.safetensors").exists() and not a.force:
            print(f"{out} exists")
            continue
        out.mkdir(parents=True, exist_ok=True)
        for f in RUN_A.iterdir():
            if f.name != "model.safetensors":
                shutil.copy(f, out / f.name)
        gen = torch.Generator().manual_seed(0)
        mixed = {k: sround((1 - alpha) * sft[k].float() + alpha * rl[k].float(), gen) for k in sft}
        save_file(mixed, str(out / "model.safetensors.tmp"), metadata={"format": "pt"})
        (out / "model.safetensors.tmp").rename(out / "model.safetensors")
        print(f"wrote {out}")
    d = {k: (rl[k].float() - sft[k].float()).norm().item() / max(sft[k].float().norm().item(), 1e-8) for k in sft}
    print(f"relative change SFT -> A: mean {sum(d.values()) / len(d):.4f}, max {max(d.values()):.4f}")


if __name__ == "__main__":
    main()
