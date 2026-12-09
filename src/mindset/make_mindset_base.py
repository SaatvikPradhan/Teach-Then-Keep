"""Stage 2 starting point for the token form of mindsets: Qwen2.5-Math-1.5B base plus M new special tokens
<|mindset_0..M-1|> (proposal: "mindset tokens are added as new special tokens, and training starts from the base
model"). The tokens take spare rows of the embedding matrix (151,936 rows, ~151,665 used). Each starts at a distinct
random point, N(mean, per-dim std of the real embeddings), so they carry no meaning but are as far apart as ordinary
tokens. (Stage 1 found that starting them all at the mean embedding leaves them identical: at small learning rates
they never separate, so the model cannot tell the mindsets apart.) Saved as a model dir that both Oat's vLLM actors and its learners
load (--pretrain).

    /data/szp6118/conda-envs/oat/bin/python src/mindset/make_mindset_base.py --m 4   -> out/stage2/base_m4/
Build it with the oat env: transformers 5 saves the extra special tokens in a format transformers 4.51 cannot read."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402

BASE = "/data/szp6118/models/Qwen2.5-Math-1.5B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.base)
    n_before = len(tok)
    new = [f"<|mindset_{i}|>" for i in range(args.m)]
    tok.add_special_tokens({"additional_special_tokens": new})
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16)  # torch_dtype: the oat env has transformers 4.51
    emb = model.get_input_embeddings().weight
    assert len(tok) <= emb.shape[0], "no spare embedding rows"
    ids = tok.convert_tokens_to_ids(new)
    with torch.no_grad():
        real = emb[:n_before].float()
        mean, std = real.mean(0), real.std(0)
        gen = torch.Generator().manual_seed(args.seed)
        for i in ids:
            emb[i] = (mean + std * torch.randn(mean.shape, generator=gen)).to(emb.dtype)
        t = emb[ids].float()
        d = torch.cdist(t, t)
        print(f"new-token pairwise distance {d[d > 0].mean().item():.3f}")
    out = OUT / "stage2" / f"base_m{args.m}"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"{out}: tokens {dict(zip(new, ids))}")


if __name__ == "__main__":
    main()
