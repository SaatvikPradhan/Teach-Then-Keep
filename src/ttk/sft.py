"""Idea 1, step 3b (Dec 3): full fine-tune of Qwen2.5-Math-1.5B base on the multi-strategy SFT set (build_sft.py).

Loss on the response tokens only (the prompt, hint included, is masked), so the model learns to follow the hint, not to
write it. fp32 weights with bf16 autocast, AdamW, warmup 3% then cosine, gradient checkpointing; as src/stage1/09_sft.py
without the new tokens. Responses longer than --max-resp tokens are dropped (RL generates at most 3000).
One GPU, or several with torchrun (each rank takes a slice of every batch; gradients summed by all_reduce):

  CUDA_VISIBLE_DEVICES=3 python src/ttk/sft.py
  CUDA_VISIBLE_DEVICES=3,4 torchrun --nproc_per_node 2 src/ttk/sft.py
Saves a bf16 HF model (with tokenizer) that Oat's --pretrain and vLLM load directly: out/idea1/sft/."""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = "/data/szp6118/models/Qwen2.5-Math-1.5B"
END = "<|im_end|>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/idea1/sft.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "out/idea1/sft"))
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=32, help="sequences per optimizer step (all GPUs together)")
    ap.add_argument("--micro", type=int, default=4, help="sequences per forward pass")
    ap.add_argument("--max-resp", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="first N examples only (smoke test)")
    ap.add_argument("--lora-rank", type=int, default=0, help="Dec 12, larger models: LoRA rank (0 = full fine-tune). "
                    "bf16 frozen base, fp32 adapters on every linear layer; merged into the base when saved")
    ap.add_argument("--lora-alpha", type=int, default=0, help="default 2 x rank")
    ap.add_argument("--tag", default="idea1-sft", help="process name: Saatvik-<tag>-r<rank>")
    args = ap.parse_args()

    import setproctitle
    import torch
    import torch.distributed as dist
    from transformers import AutoModelForCausalLM, AutoTokenizer

    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if world > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    setproctitle.setproctitle(f"Saatvik-{args.tag}-r{rank}")
    dev = "cuda"
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    say = (lambda *x, **k: print(*x, **k, flush=True)) if rank == 0 else (lambda *x, **k: None)

    tok = AutoTokenizer.from_pretrained(args.base)
    if args.lora_rank:
        from peft import LoraConfig, get_peft_model
        model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16).to(dev)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(
            r=args.lora_rank, lora_alpha=args.lora_alpha or 2 * args.lora_rank, lora_dropout=0.0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        for q in model.parameters():
            if q.requires_grad:
                q.data = q.data.float()
        n_tr = sum(q.numel() for q in model.parameters() if q.requires_grad)
        print(f"LoRA rank {args.lora_rank}: {n_tr / 1e6:.0f}M trainable parameters", flush=True) if rank == 0 else None
    else:
        model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).to(dev)
        model.gradient_checkpointing_enable()
    model.config.use_cache = False

    examples, dropped = [], 0
    for l in list(open(args.data))[: args.limit]:
        r = json.loads(l)
        p = tok.encode(r["prompt"], add_special_tokens=False)
        resp = tok.encode(r["response"] + END, add_special_tokens=False)
        if len(resp) > args.max_resp:
            dropped += 1
            continue
        examples.append((p + resp, len(p)))
    steps_per_epoch = math.ceil(len(examples) / args.batch)
    total = steps_per_epoch * args.epochs
    say(f"{len(examples)} examples ({dropped} dropped as too long), {total} steps on {world} GPU(s), "
        f"max length {max(len(e[0]) for e in examples)}")

    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model.train()
    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)  # same seed on every rank, so all ranks see the same batches
        for b in range(0, len(order), args.batch):
            batch = [examples[i] for i in order[b:b + args.batch]]
            n_tok = sum(len(ids) - p for ids, p in batch)  # loss = mean over the response tokens of the whole batch
            mine = batch[rank::world]
            loss_sum = 0.0
            for m in range(0, len(mine), args.micro):
                mb = mine[m:m + args.micro]
                L = max(len(ids) for ids, _ in mb)
                ids = torch.full((len(mb), L), pad)
                labels = torch.full((len(mb), L), -100)
                att = torch.zeros((len(mb), L), dtype=torch.long)
                for j, (x, p) in enumerate(mb):
                    ids[j, :len(x)] = torch.tensor(x)
                    labels[j, p:len(x)] = torch.tensor(x[p:])
                    att[j, :len(x)] = 1
                ids, labels, att = ids.to(dev), labels.to(dev), att.to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=ids, attention_mask=att).logits
                logits = logits[:, :-1].float()
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                                         labels[:, 1:].reshape(-1), ignore_index=-100,
                                                         reduction="sum") / n_tok
                loss.backward()
                loss_sum += loss.item()
                del logits, loss
            if world > 1:
                for q in params:
                    if q.grad is None:
                        q.grad = torch.zeros_like(q)
                    dist.all_reduce(q.grad)
                t = torch.tensor([loss_sum], device=dev)
                dist.all_reduce(t)
                loss_sum = t.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == total:
                say(f"epoch {epoch} step {step}/{total} loss {loss_sum:.4f} lr {sched.get_last_lr()[0]:.2e} "
                    f"{(time.time() - t0) / 60:.0f} min")

    if rank == 0:
        if args.lora_rank:
            model.save_pretrained(args.out + "_adapter")
            model = model.merge_and_unload()
        model.config.use_cache = True
        model.to(torch.bfloat16).save_pretrained(args.out)
        # Dec 3: transformers 5 (this env) writes config/tokenizer files that the oat env's transformers 4.51 and
        # vLLM can't read; the weights are unchanged in format, so use the base model's own files instead
        import shutil
        for f in ("chat_template.jinja",):
            if os.path.exists(os.path.join(args.out, f)):
                os.remove(os.path.join(args.out, f))
        for f in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                  "merges.txt"):
            shutil.copy(os.path.join(args.base, f), args.out)
        # the SFT model ends its answer with <|im_end|> (trained that way), while the base files stop generation only
        # at <|endoftext|>: make <|im_end|> the eos everywhere, so vLLM (eval and Oat's rollouts) stops there.
        # Without this, 70% of answers ran to the length limit (Dec 3).
        im_end = tok.convert_tokens_to_ids(END)
        for f, key, val in (("tokenizer_config.json", "eos_token", END), ("config.json", "eos_token_id", im_end),
                            ("generation_config.json", "eos_token_id", [im_end, tok.convert_tokens_to_ids("<|endoftext|>")])):
            p = os.path.join(args.out, f)
            d = json.load(open(p))
            d[key] = val
            json.dump(d, open(p, "w"), indent=2)
        say(f"saved {args.out} after {(time.time() - t0) / 60:.0f} min")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
