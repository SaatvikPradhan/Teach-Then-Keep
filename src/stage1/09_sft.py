"""Stage 1 (H1): fine-tune Qwen2.5-Math-1.5B base on correct solutions that start with a new strategy-type token
(08_stage1_data.py sft): <|mindset_i|> sits at the start of the assistant turn, right before the solution, and is
masked from the loss, so the model learns to follow the token, never to pick it. The control trains on the same
solutions with the tokens shuffled.

The new tokens use spare rows of Qwen2.5's embedding matrix (151,936 rows, ~151,665 used). Full fine-tuning in fp32
with bf16 autocast, one GPU.

--init mean (runs 1 and B) set all new tokens to the mean embedding. That was a bug: the tokens start identical, and at
lr 1e-5 they ended 0.005 apart (two ordinary tokens are ~1.7 apart), so the model could not tell them apart and H1 was
never really tested. Plan C: --init random draws each token from N(mean, per-dim std of the real embeddings), so they
start as far apart as ordinary tokens, and --new-lr trains those rows (as a separate parameter) at a higher rate.

    CUDA_VISIBLE_DEVICES=1 python src/stage1/09_sft.py --data data/stage1/sft_real.jsonl --out out/stage1/sft_real
    CUDA_VISIBLE_DEVICES=2 python src/stage1/09_sft.py --data data/stage1/sft_shuffled.jsonl --out out/stage1/sft_shuffled"""
import argparse
import json
import math
import random
import time

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: common.py, judge.py
from common import ROOT, name_process, read_jsonl

BASE = "/data/szp6118/models/Qwen2.5-Math-1.5B"
TEMPLATE = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n{problem}\nPlease reason step by step, and put your final answer within "
            "\\boxed{{}}.<|im_end|>\n<|im_start|>assistant\n")  # 02_generate.py's qwen-boxed
END = "<|im_end|>"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=32, help="sequences per optimizer step")
    ap.add_argument("--micro", type=int, default=4, help="sequences per forward pass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--meta", default=str(ROOT / "data" / "stage1" / "sft_types.json"))
    ap.add_argument("--device", default="cuda", help="cpu for a smoke test")
    ap.add_argument("--limit", type=int, default=None, help="first N examples only (smoke test)")
    ap.add_argument("--init", choices=["mean", "random"], default="random")
    ap.add_argument("--new-lr", type=float, default=1e-3, help="lr for the new token rows (0: same as --lr, inside "
                    "the embedding matrix, as in runs 1 and B)")
    args = ap.parse_args()
    name_process("sft-" + args.out.rstrip("/").split("/")[-1])

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    meta = json.loads(open(args.meta).read())
    dev = args.device
    new_tokens = list(meta["tokens"].values())
    tok = AutoTokenizer.from_pretrained(args.base)
    n_before = len(tok)
    tok.add_special_tokens({"additional_special_tokens": new_tokens})
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).to(dev)
    emb = model.get_input_embeddings().weight
    if len(tok) > emb.shape[0]:
        model.resize_token_embeddings(len(tok))
        emb = model.get_input_embeddings().weight
    new_ids = tok.convert_tokens_to_ids(new_tokens)
    with torch.no_grad():
        mean = emb[:n_before].mean(0)
        std = emb[:n_before].std(0)
        gen = torch.Generator().manual_seed(args.seed)
        for i in new_ids:
            emb[i] = mean if args.init == "mean" else mean + std * torch.randn(mean.shape, generator=gen).to(mean)
        out_emb = model.get_output_embeddings().weight
        if out_emb.data_ptr() != emb.data_ptr():  # untied head: start the new rows there at the mean too
            for i in new_ids:
                out_emb[i] = out_emb[:n_before].mean(0)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    examples = []
    for r in read_jsonl(args.data)[: args.limit]:
        prompt = tok.encode(TEMPLATE.format(problem=r["problem"]) + r["token"], add_special_tokens=False)
        resp = tok.encode(r["response"] + END, add_special_tokens=False)
        examples.append((prompt + resp, len(prompt)))
    steps_per_epoch = math.ceil(len(examples) / args.batch)
    total = steps_per_epoch * args.epochs
    print(f"{len(examples)} examples, {total} steps, max length {max(len(e[0]) for e in examples)}, "
          f"new tokens {dict(zip(new_tokens, new_ids))}")

    new_rows = None
    if args.new_lr > 0:  # the new rows as their own parameter, swapped into the input embeddings
        new_rows = torch.nn.Parameter(emb[new_ids].detach().clone())
        new_ids_t = torch.tensor(new_ids, device=dev)
    groups = [{"params": list(model.parameters()), "lr": args.lr}]
    if new_rows is not None:
        groups.append({"params": [new_rows], "lr": args.new_lr})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)

    def embed(ids):
        x = model.get_input_embeddings()(ids)
        if new_rows is None:
            return x
        for k in range(len(new_ids)):
            x = torch.where((ids == new_ids_t[k])[..., None], new_rows[k].to(x.dtype), x)
        return x

    def spread():
        t = new_rows.detach() if new_rows is not None else emb[new_ids].detach()
        d = torch.cdist(t.float(), t.float())
        return f"new-token pairwise distance {d[d > 0].mean().item():.3f}"
    print(spread(), flush=True)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model.train()
    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for b in range(0, len(order), args.batch):
            batch = [examples[i] for i in order[b:b + args.batch]]
            n_tok = sum(len(ids) - p for ids, p in batch)  # loss is averaged over response tokens of the whole batch
            loss_sum = 0.0
            for m in range(0, len(batch), args.micro):
                mb = batch[m:m + args.micro]
                L = max(len(ids) for ids, _ in mb)
                ids = torch.full((len(mb), L), pad)
                labels = torch.full((len(mb), L), -100)
                att = torch.zeros((len(mb), L), dtype=torch.long)
                for j, (x, p) in enumerate(mb):
                    ids[j, :len(x)] = torch.tensor(x)
                    labels[j, p:len(x)] = torch.tensor(x[p:])
                    att[j, :len(x)] = 1
                ids, labels, att = ids.to(dev), labels.to(dev), att.to(dev)
                with torch.autocast(dev.split(":")[0], dtype=torch.bfloat16):
                    logits = model(inputs_embeds=embed(ids), attention_mask=att).logits
                logits = logits[:, :-1].float()
                tgt = labels[:, 1:]
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                                         ignore_index=-100, reduction="sum") / n_tok
                loss.backward()
                loss_sum += loss.item()
                del logits, loss
            torch.nn.utils.clip_grad_norm_([q for g in groups for q in g["params"]], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == total:
                print(f"epoch {epoch} step {step}/{total} loss {loss_sum:.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{time.time() - t0:.0f}s {spread()}", flush=True)

    if new_rows is not None:
        with torch.no_grad():
            emb[new_ids] = new_rows.detach()
    print(spread())
    model.config.use_cache = True
    model.to(torch.bfloat16).save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"saved {args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
