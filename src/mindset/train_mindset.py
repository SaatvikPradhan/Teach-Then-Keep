"""Stage 2 (H2): mindset-conditioned RLVR on the Oat-Zero recipe (understand-r1-zero/train_zero_math.py, Dr. GRPO).

The four configurations of proposal 6.2, all with G = --num_samples rollouts per problem:
  (i)   plain Dr. GRPO           --num_mindsets 0 --novelty_lambda 0
  (ii)  mindsets, no novelty     --num_mindsets 4 --novelty_lambda 0
  (iii) novelty, no mindsets     --num_mindsets 0 --novelty_lambda L   (nu over all other correct rollouts of the group)
  (iv)  full method              --num_mindsets 4 --novelty_lambda L

Mindsets: num_samples/M rollouts per problem under each mindset, kept together so the learner's groups of num_samples
are one problem. --mindset_form token puts <|mindset_i|> right after the assistant turn starts (needs --pretrain
out/stage2/base_m4 from make_mindset_base.py); --mindset_form text adds the i-th entry of --mindset_texts (a json
list of instructions) at the end of the user turn.

Novelty (proposal Eq. 2): r(a) = c(a) (1 + lambda nu(a)), nu(a) = fraction of correct rollouts under the other
mindsets whose strategy type differs from a's (1 if there are none). Types come from the strategy-type judge served
by scripts/measure/judge_server.sh (--judge_url) with data/types/types.json; only correct, untruncated rollouts are judged.
A correct rollout the judge can't type gets nu = 0 and doesn't count for the others.

Run through run_oat.py (keeps Oat on the GPUs in CUDA_VISIBLE_DEVICES) with PYTHONPATH covering understand-r1-zero
and Multitudes/src; see scripts/mindset/mindset_smoke.sh."""
import concurrent.futures as cf
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import List, Literal

import numpy as np
import requests
import tree
from oat.args import default_args_validation, get_default_args
from oat.interface import get_program, lp
from oat.types import TrajectoryData

import train_zero_math as tz
from judge import (TYPE_MAX_CHARS, TYPE_PROMPT, TYPE_PROMPT_BLIND, has_hint_words, has_hint_words_all, mask_hint_words,
                   mask_hint_words_all, parse_type, type_list)

TYPES_PATH = "/data/szp6118/Multitudes/data/types/types.json"
TEXT_INSERT = "<|im_end|>\n<|im_start|>assistant\n"


@dataclass
class MindsetArgs(tz.ZeroMathArgs):
    num_mindsets: int = 0
    mindset_form: Literal["token", "text"] = field(default="token")
    mindset_texts: str = ""  # json list of instructions, for --mindset_form text
    novelty_lambda: float = 0.0
    judge_url: str = "http://localhost:8417/v1"
    judge_threads: int = 128
    types_path: str = TYPES_PATH
    # Nov 28: mask the hints' own phrases in the rollout and use the hint-blind judge prompt (src/judge.py), so the
    # novelty reward can't be earned by repeating the hint's wording (out/stage2/hint_check.md)
    blind_judge: bool = False
    # Dec 4 (Idea 1 run D): share of problems per step trained with NO hint (all G rollouts get the plain prompt and the
    # plain correctness reward, no judging), so the model keeps practising the no-hint setting that MATH-500 tests
    nohint_frac: float = 0.0
    # Dec 12 (Option C): per-problem hints from all 21 types. Path to data/optc/applicable.jsonl (the 27B's fitting
    # types per problem). Needs --num_mindsets 4 --mindset_form text: each problem's 4 prompt slots get min(K, 4) of its
    # K types (random each step; K = 2 -> each twice, K = 3 -> one twice), hint = the type's instruction. Problems with
    # K < 2 get the plain prompt and plain reward. Novelty counts slots of the same type as one mindset; the judge
    # masks all 21 instructions' phrases.
    problem_types: str = ""


class MindsetActor(tz.ZeroMathActor):
    def init(self, actor_id, save_path):
        super().init(actor_id, save_path)
        a = self.args
        self.M = max(1, a.num_mindsets)
        assert a.num_samples % self.M == 0, "num_samples must be a multiple of num_mindsets"
        self.ptypes = None
        if a.problem_types:
            assert a.num_mindsets == 4 and a.mindset_form == "text", "--problem_types needs 4 text mindsets"
            all_types = json.load(open(a.types_path))["types"]
            self.texts = [t["instruction"] for t in all_types]
            idx = {t["id"]: k for k, t in enumerate(all_types)}
            self.ptypes = {}
            for l in open(a.problem_types):
                r = json.loads(l)
                if r["split"] in ("train", "rl"):
                    self.ptypes[r["problem"].strip()] = [idx[t] for t in r["types"] if t in idx]
            logging.info(f"Option C: fitting types for {len(self.ptypes)} problems")
        elif a.num_mindsets and a.mindset_form == "text":
            self.texts = json.load(open(a.mindset_texts))
            assert len(self.texts) >= a.num_mindsets
        if a.novelty_lambda > 0:
            types = json.load(open(a.types_path))["types"]
            self.type_ids = {t["id"] for t in types}
            self.type_block = type_list(types)
            self.session = requests.Session()
            self.pool = cf.ThreadPoolExecutor(a.judge_threads)
            # every judged group, for checking later whether the mindsets drift onto different types
            self.types_log = os.path.join(save_path, f"types_actor{actor_id}.jsonl")
        self.n_steps = 0
        self.actor_id = actor_id

    def with_mindset(self, formatted, m):
        if not self.args.num_mindsets:
            return formatted
        if self.args.mindset_form == "token":
            return formatted + f"<|mindset_{m}|>"
        assert formatted.endswith(TEXT_INSERT), "text mindsets need the qwen_math template"
        return formatted[: -len(TEXT_INSERT)] + "\n" + self.texts[m] + TEXT_INSERT

    def judge_type(self, problem, response):
        if self.args.blind_judge:
            mask = mask_hint_words_all if self.ptypes is not None else mask_hint_words
            msg = TYPE_PROMPT_BLIND.format(types=self.type_block, problem=problem,
                                           solution=mask(response)[-TYPE_MAX_CHARS:])
        else:
            msg = TYPE_PROMPT.format(types=self.type_block, problem=problem, solution=response[-TYPE_MAX_CHARS:])
        for attempt in range(3):
            try:
                r = self.session.post(self.args.judge_url + "/chat/completions", timeout=600, json={
                    "model": "judge", "messages": [{"role": "user", "content": msg}], "temperature": 0.0,
                    "max_tokens": 80})
                return parse_type(r.json()["choices"][0]["message"]["content"], self.type_ids)[0]
            except Exception as e:  # judge hiccup: retry, then give up on this rollout (nu = 0)
                logging.warning(f"judge call failed ({attempt}): {e}")
                time.sleep(2)
        return "judge_error"

    def novelty(self, mindset_of, correct, types):
        """nu for each rollout of one group (proposal Eq. 2); 0 where not correct or untyped."""
        ok = [c and t in self.type_ids for c, t in zip(correct, types)]
        nu = []
        for j in range(len(correct)):
            if not ok[j]:
                nu.append(0.0)
                continue
            if self.args.num_mindsets:
                others = [k for k in range(len(correct)) if ok[k] and mindset_of[k] != mindset_of[j]]
            else:
                others = [k for k in range(len(correct)) if ok[k] and k != j]
            nu.append(1.0 if not others else sum(types[k] != types[j] for k in others) / len(others))
        return nu

    def step(self, prompts, formatted_prompts, references=None):
        assert not self.eval_mode
        info = {}
        M, G = self.M, self.args.num_samples
        sp = self.sampling_params.clone()
        sp.n = G // M
        # no-hint problems this step (--nohint_frac): plain prompt for all G rollouts, marked mindset -1
        rng = np.random.default_rng([self.args.seed, self.actor_id, self.n_steps])
        nohint = [bool(self.args.num_mindsets) and rng.random() < self.args.nohint_frac for _ in formatted_prompts]
        slots = [list(range(M))] * len(prompts)  # mindset (hint) index of each of the M prompt slots
        if self.ptypes is not None:  # Option C: each problem's own types
            slots = []
            for i, f in enumerate(formatted_prompts):
                K = self.ptypes.get(_problem_text(f), [])
                if nohint[i] or len(K) < 2:
                    nohint[i] = True
                    slots.append(None)
                    continue
                pick = [int(x) for x in rng.choice(K, size=min(M, len(K)), replace=False)]
                extra = [int(x) for x in rng.choice(pick, size=M % len(pick), replace=False)] if M % len(pick) else []
                slots.append(pick * (M // len(pick)) + extra)
            info["actor/hinted_types_per_problem"] = float(np.mean([len(set(s)) for s in slots if s] or [0]))
            info["actor/unmatched_problems"] = int(sum(_problem_text(f) not in self.ptypes for f in formatted_prompts))
        expanded = [f if nohint[i] else self.with_mindset(f, slots[i][m]) for i, f in enumerate(formatted_prompts)
                    for m in range(M)]
        st = time.time()
        outputs = self.generate(expanded, sp)
        info["actor/generate_time"] = time.time() - st

        # regroup: problem i -> its G rollouts, mindset by mindset
        cand, ptok, rids, rlogp, mind, no_eos, lens = [], [], [], [], [], [], []
        for i in range(len(prompts)):
            cand.append([]), ptok.append([]), rids.append([]), rlogp.append([]), mind.append([]), no_eos.append([])
            for m in range(M):
                o = outputs[i * M + m]
                for c in o.outputs:
                    cand[i].append(c.text)
                    ptok[i].append(o.prompt_token_ids)
                    rids[i].append(c.token_ids)
                    rlogp[i].append([item[c.token_ids[t]].logprob for t, item in enumerate(c.logprobs)])
                    mind[i].append(-1 if nohint[i] else slots[i][m])
                    no_eos[i].append(c.finish_reason == "length")
                    lens.append(len(c.token_ids))

        st = time.time()
        rewards, oracle_infos = self.oracle.get_reward(
            [p for p in prompts for _ in range(G)], tree.flatten(cand), [r for r in references for _ in range(G)])
        info["actor/verify_time"] = time.time() - st
        correct = (rewards.reshape(len(prompts), G).numpy() > 0) & ~np.array(no_eos)
        info["actor/rewards"] = rewards.mean().item()
        info["actor/num_data"] = rewards.numel()
        info["actor/formatted"] = np.mean([x["formatted"] for x in oracle_infos])
        info["actor/response_tok_len"] = np.mean(lens)
        info["actor/no_eos_count"] = int(np.array(no_eos).sum())
        for m in (range(M) if self.ptypes is None else []):
            info[f"actor/accuracy_mindset{m}"] = float(np.mean([correct[i][j] for i in range(len(prompts))
                                                                 for j in range(G) if mind[i][j] == m]))
        if any(nohint):
            info["actor/nohint_problems"] = int(sum(nohint))
            info["actor/accuracy_nohint"] = float(np.mean([correct[i][j] for i in range(len(prompts)) if nohint[i]
                                                           for j in range(G)]))
        # share of rollouts repeating a hint's wording (the λ 2 run's shortcut), overall and per mindset
        echo_fn = has_hint_words_all if self.ptypes is not None else has_hint_words
        echo = [[echo_fn(t) for t in row] for row in cand]
        info["actor/hint_echo"] = float(np.mean(echo))
        for m in (range(M) if self.ptypes is None else []):
            info[f"actor/hint_echo_mindset{m}"] = float(np.mean([echo[i][j] for i in range(len(prompts))
                                                                 for j in range(G) if mind[i][j] == m]))

        final = correct.astype(float)
        if self.args.novelty_lambda > 0:
            st = time.time()
            jobs = {(i, j): self.pool.submit(self.judge_type, prompts[i], cand[i][j])
                    for i in range(len(prompts)) for j in range(G) if correct[i][j] and not nohint[i]}
            types = [[jobs[(i, j)].result() if (i, j) in jobs else None for j in range(G)] for i in range(len(prompts))]
            info["actor/judge_time"] = time.time() - st
            info["actor/judged"] = len(jobs)
            info["actor/judge_untyped"] = sum(t not in self.type_ids for row in types for t in row if t is not None)
            nus = []
            for i in range(len(prompts)):
                if nohint[i]:  # plain correctness reward
                    continue
                nu = self.novelty(mind[i], list(correct[i]), types[i])
                nus += [n for n, c in zip(nu, correct[i]) if c]
                final[i] = correct[i] * (1 + self.args.novelty_lambda * np.array(nu))
            info["actor/novelty_mean"] = float(np.mean(nus)) if nus else 0.0
            # how many distinct types per problem among correct rollouts, and per mindset
            info["actor/types_per_problem"] = float(np.mean([len({t for t in row if t in self.type_ids}) or 0
                                                             for i, row in enumerate(types) if not nohint[i]] or [0]))
            # do the mindsets separate? share of typed correct pairs with different types, across mindsets vs
            # within one mindset (cross > same means the mindset, not just the sampling, changes the strategy)
            cross, same = [], []
            for i in range(len(prompts)):
                ok = [j for j in range(G) if types[i][j] in self.type_ids]
                for x, a in enumerate(ok):
                    for b in ok[x + 1:]:
                        (same if mind[i][a] == mind[i][b] else cross).append(types[i][a] != types[i][b])
            info["actor/diff_cross_mindset"] = float(np.mean(cross)) if cross else 0.0
            info["actor/diff_same_mindset"] = float(np.mean(same)) if same else 0.0
            with open(self.types_log, "a") as f:
                for i in range(len(prompts)):
                    f.write(json.dumps({"step": self.n_steps, "problem": prompts[i], "mindset": mind[i],
                                        "correct": [bool(c) for c in correct[i]], "type": types[i],
                                        "echo": echo[i], "nohint": nohint[i]}) + "\n")
        self.n_steps += 1
        logging.info(f"actor reward {final.mean():.3f}, accuracy {correct.mean():.3f}")

        trajectory_data = []
        for i in range(len(prompts)):
            for j in range(G):
                dense = [0] * len(rids[i][j])
                dense[-1] = float(final[i][j])
                trajectory_data.append(TrajectoryData(
                    prompt=prompts[i], prompt_ids=ptok[i][j], response=cand[i][j], response_ids=rids[i][j],
                    response_logprobs=rlogp[i][j], rewards=dense,
                    loss_mask=not no_eos[i][j] if self.args.ignore_no_eos else True, info=info))
        return self.ipc_client.serialize_ipc(trajectory_data)


class MindsetLearner(tz.ZeroMathLearner):
    def _apply_template(self, example):
        # train_zero_math.py reads a module-level `args` here, which only exists when that file is the main script
        example[self.args.input_key] = tz.TEMPLATE_FACTORY[self.args.prompt_template](example[self.args.input_key])
        return example

    def _broadcast_to_vllm(self):
        """Dec 12, LoRA (--lora_rank > 0) for 14B+: Oat sends every named parameter of the PEFT model to vLLM, whose
        names (base_model.model...base_layer.weight, lora_A/lora_B) vLLM doesn't know. Instead send, for each LoRA
        layer, the merged weight W + scaling * B @ A under the base name; frozen weights (embeddings, norms, lm_head)
        never change, so vLLM keeps its own copy. Full fine-tuning uses Oat's own broadcast."""
        if not self.args.lora_rank:
            return super()._broadcast_to_vllm()
        import deepspeed
        import torch
        import torch.distributed as dist
        dist.barrier()
        reset = []
        if self.args.enable_prefix_caching and self.strategy.is_group_rank_0():
            reset = [actor.futures.reset_prefix_cache() for actor in self.actors]
        model = self.model.model.module
        layers = [(n, m) for n, m in model.named_modules() if hasattr(m, "lora_A") and "default" in m.lora_A]
        torch.cuda.empty_cache()
        for k, (n, m) in enumerate(layers, 1):
            name = n.replace("base_model.model.", "", 1) + ".weight"
            ps = [m.base_layer.weight, m.lora_A["default"].weight, m.lora_B["default"].weight]
            with deepspeed.zero.GatheredParameters(ps, enabled=self.strategy.args.zero_stage == 3):
                if self.strategy.is_group_rank_0():
                    W, A, B = ps
                    merged = (W.float() + m.scaling["default"] * (B.float() @ A.float())).to(W.dtype).contiguous()
                    futs = [actor.futures.update_weight(name, dtype=_type_code(merged.dtype), shape=merged.shape,
                                                        empty_cache=k == len(layers)) for actor in self.actors]
                    dist.broadcast(merged, 0, group=self._model_update_group)
                    _ = [f.result() for f in futs]
                    del merged
        _ = [f.result() for f in reset]
        torch.cuda.empty_cache()
        dist.barrier()
        logging.info(f"LoRA-merged weights ({len(layers)} layers) @version={self.pi_beta_version} broadcasted")


def _problem_text(formatted):
    """The problem inside the qwen_math template (Oat passes the templated text as the prompt)."""
    head = "<|im_start|>user\n"
    x = formatted.split(head, 1)[-1]
    return x[: -len(TEXT_INSERT)].strip() if x.endswith(TEXT_INSERT) else x.strip()


def _type_code(dtype):
    from oat.learners import base as oat_base
    return oat_base.torch_type_codec(dtype)


if __name__ == "__main__":
    args: MindsetArgs = get_default_args(MindsetArgs)
    args.algo = "PPO"
    args.online_evaluation = True
    args = default_args_validation(args)
    tz.args = args
    program, local_resources = get_program(args, learner_cls=MindsetLearner, actor_cls=MindsetActor)
    lp.launch(program, launch_type=args.launch_type, local_resources=local_resources, terminal="current_terminal")
