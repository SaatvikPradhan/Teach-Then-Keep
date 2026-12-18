"""Prior-method baselines for the Teach, Then Keep paper, ported into the shared Dr. GRPO recipe.

Every run starts from the multi-strategy fine-tuned model and uses Saatvik's Idea 1 recipe unchanged (Oat, Dr. GRPO,
48 problems x 16 rollouts per step, 200 steps, lr 1e-6, KL 0, one PPO epoch, temperature 1, 3000 tokens, plain prompts
without hints). Only the reward / advantage of each rollout differs (--baseline):

  unlikely  He, Fried, Welleck 2025, "Rewarding the Unlikely" (official code: AndreHe02/rewarding-unlikely-release,
            verl/trainer/ppo/ray_lean_trainer.py::_compute_advantages). All G rollouts of a problem are ranked by mean
            token log-probability under the sampling policy, least likely = rank 0, and
                r_i = c_i * (1 - beta_rank * rank_i / G),  beta_rank = 0.25 (--rank_penalty)
            so the most likely correct answers are paid least.

  outcome   Song, Kempe, Munos 2025, "Outcome-based Exploration", Batch variant (no official code). Within the G
            rollouts, b_i = -(1/G) * sum_{j != i} 1[a_i = a_j] over final answers a, added to the advantage (not the
            reward): A_i = (c_i - mean c) + coef * b_i, coef = 0.2 (the paper's value for Qwen, --bonus_coef). Groups whose
            answers are all correct get no bonus (the paper's rule for its UCB variants, same reason). The tokens of the
            final answer (inside the last \\boxed{}) are left out of the policy loss (--answer_mask), as in the paper.
            Correct answers count as one answer (they are equivalent); other answers are compared as normalized strings.

  polyepo   Orney et al. 2026, "Poly-EPO" (no official code). Every rollout gets a strategy cluster; for all
            C(G, n) subsets S of size n = 4 (--set_size): f(S) = mean_{y in S} c(y) * |distinct clusters in S| / n,
            A#(S) = f(S) - mean_S f(S), and each rollout's advantage is the mean A# over the subsets that contain it.
            With all subsets enumerated these advantages already average to zero in each group, so they are handed to
            Dr. GRPO as the reward and its group-mean subtraction leaves them unchanged.

  darling   Li et al. 2025, "DARLING" (official code: facebookresearch/darling,
            verl/verl/utils/reward_score/partition_reward_vllm_serve.py). Rollouts are partitioned into equivalence
            classes; div_i = (G - |class(i)|) / (G - 1), floored at 0.1 (--darling_floor); r_i = c_i * div_i. Dr. GRPO
            (no std normalization) matches their norm_adv_by_std_in_grpo=False.

Clusters for polyepo and darling: the paper's own clusterers are not usable here (DARLING's math classifier is not
released; Poly-EPO prompts a 4B judge with its own clustering prompt), so both use the same hint-blind Qwen3.5-27B
strategy-type judge (21 types) as the novelty reward of our method and ablation N. Every untruncated rollout of a
problem with at least one correct rollout is labeled, correct or not (both methods cluster all rollouts); truncated or
unlabeled rollouts are a degenerate cluster: left out of Poly-EPO's distinct count, and a class of their own in DARLING.
Problems with no correct rollout get reward 0 for every rollout under both methods, so they are not judged.

Side channel to the learner: Oat reads only rewards[-1] of each rollout's dense reward list, so rewards[-2] carries an
advantage offset (outcome) and earlier entries mark answer tokens to drop from the loss (outcome, --answer_mask).

Run through src/mindset/run_oat.py --script src/baselines/train_baselines.py (scripts/baselines_rl.sh)."""
import concurrent.futures as cf
import itertools
import json
import logging
import os
import re
import time
from dataclasses import dataclass

import numpy as np
import requests
import torch
import torch.distributed as dist
from tqdm import tqdm
import tree
from oat.args import default_args_validation, get_default_args
from oat.interface import get_program, lp
from oat.types import TrajectoryData

import train_mindset as tm
import train_zero_math as tz
from judge import type_list


@dataclass
class BaselineArgs(tm.MindsetArgs):
    baseline: str = "unlikely"  # unlikely | outcome | polyepo | darling
    rank_penalty: float = 0.25  # unlikely: beta_rank
    bonus_coef: float = 0.2  # outcome: c
    answer_mask: bool = True  # outcome: no gradient through the final answer's tokens
    set_size: int = 4  # polyepo: n
    darling_floor: float = 0.1  # darling: minimum diversity score
    # Full resumable checkpoints (model + optimizer + scheduler + step counters + data-order seed), separate from the
    # HF exports in saved_models/ (save_steps). Every ckpt_every steps into <save_path>/resume/step_*, keeping the last
    # ckpt_keep. resume_from: a resume/ dir (latest tag) or resume/step_* dir; training continues at the next step with
    # the same data order, as if never stopped.
    ckpt_every: int = 0
    ckpt_keep: int = 2
    resume_from: str = ""


def last_boxed_span(text):
    """(start, end) character span of the content of the last \\boxed{...}, or None."""
    k = text.rfind("\\boxed{")
    if k < 0:
        return None
    s = k + len("\\boxed{")
    depth = 1
    for e in range(s, len(text)):
        if text[e] == "{":
            depth += 1
        elif text[e] == "}":
            depth -= 1
            if depth == 0:
                return s, e
    return None


def norm_answer(a):
    a = re.sub(r"\\left|\\right|\\!|\\,|\\;|\\ |\s", "", a)
    return a.rstrip(".").replace("dfrac", "frac").replace("tfrac", "frac")


# ---- per-group rewards (pure functions; tested in scripts/baselines_test.py) ----

def unlikely_rewards(correct, mean_logp, beta):
    G = len(correct)
    rank = np.argsort(np.argsort(np.asarray(mean_logp)))  # 0 = least likely
    return np.asarray(correct, float) * (1 - beta * rank / G)


def batch_bonus(keys, correct):
    """b_i = -(1/G) sum_{j != i} 1[key_i = key_j]; 0 for all if every rollout is correct."""
    G = len(keys)
    if all(correct):
        return np.zeros(G)
    return np.array([-(sum(k == keys[i] for k in keys) - 1) / G for i in range(G)])


_COMBOS = {}


def polyepo_advantages(correct, clusters, n):
    """Marginal set advantages; clusters: list of hashable labels, None = degenerate (not counted as distinct)."""
    G = len(correct)
    if (G, n) not in _COMBOS:
        _COMBOS[(G, n)] = np.array(list(itertools.combinations(range(G), n)))
    C = _COMBOS[(G, n)]
    r = np.asarray(correct, float)
    ids = {c: k for k, c in enumerate(sorted({c for c in clusters if c is not None}))}
    lab = np.array([ids[c] if c is not None else -1 for c in clusters])
    L = np.sort(lab[C], axis=1)
    distinct = ((L[:, 1:] != L[:, :-1]) & (L[:, 1:] >= 0)).sum(1) + (L[:, 0] >= 0)
    f = r[C].mean(1) * distinct / n
    a_set = f - f.mean()
    adv = np.zeros(G)
    cnt = np.zeros(G)
    np.add.at(adv, C.ravel(), np.repeat(a_set, n))
    np.add.at(cnt, C.ravel(), 1)
    return adv / cnt


def darling_rewards(correct, clusters, floor):
    """clusters: labels, None = a class of its own."""
    G = len(correct)
    size = [1 if c is None else sum(d == c for d in clusters) for c in clusters]
    div = np.maximum([(G - s) / (G - 1) for s in size], floor)
    return np.asarray(correct, float) * div


class BaselineActor(tm.MindsetActor):
    def init(self, actor_id, save_path):
        super().init(actor_id, save_path)
        a = self.args
        assert a.baseline in ("unlikely", "outcome", "polyepo", "darling"), a.baseline
        assert not a.num_mindsets and not a.novelty_lambda, "baselines use plain prompts and no novelty reward"
        if a.baseline in ("polyepo", "darling"):
            types = json.load(open(a.types_path))["types"]
            self.type_ids = {t["id"] for t in types}
            self.type_block = type_list(types)
            self.session = requests.Session()
            self.pool = cf.ThreadPoolExecutor(a.judge_threads)
            self.types_log = os.path.join(save_path, f"types_actor{actor_id}.jsonl")

    def answer_token_marks(self, text, token_ids):
        """0/1 per token: 1 for tokens overlapping the last \\boxed{} content. None if the per-token decode does not
        reproduce the text (then nothing is masked)."""
        span = last_boxed_span(text)
        if span is None:
            return [0] * len(token_ids)
        # byte-level BPE: count each token's bytes (special tokens such as the stop token count 0), then compare byte
        # offsets, so multi-byte characters split across tokens don't break the alignment
        if not hasattr(self, "_byte_of"):
            from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
            self._byte_of = {v: k for k, v in bytes_to_unicode().items()}
            self._special = set(self.tokenizer.all_special_ids) | set(self.tokenizer.get_added_vocab().values())
        nbytes = []
        for i, tok in zip(token_ids, self.tokenizer.convert_ids_to_tokens(list(token_ids))):
            # ids past the tokenizer vocab (Qwen's embedding is padded) map to None and decode to nothing
            try:
                nbytes.append(0 if tok is None or i in self._special else len(bytes(self._byte_of[c] for c in tok)))
            except KeyError:
                nbytes.append(0)
        if sum(nbytes) != len(text.encode("utf-8")):
            return None
        s_b, e_b = len(text[: span[0]].encode("utf-8")), len(text[: span[1]].encode("utf-8"))
        marks, pos = [], 0
        for n in nbytes:
            marks.append(int(n > 0 and pos < e_b and pos + n > s_b))
            pos += n
        return marks

    def step(self, prompts, formatted_prompts, references=None):
        assert not self.eval_mode
        a = self.args
        info, G = {}, a.num_samples
        sp = self.sampling_params.clone()
        sp.n = G
        st = time.time()
        outputs = self.generate(formatted_prompts, sp)
        info["actor/generate_time"] = time.time() - st

        cand, ptok, rids, rlogp, no_eos = [], [], [], [], []
        for o in outputs:
            cand.append([c.text for c in o.outputs])
            ptok.append([o.prompt_token_ids] * len(o.outputs))
            rids.append([c.token_ids for c in o.outputs])
            rlogp.append([[item[c.token_ids[t]].logprob for t, item in enumerate(c.logprobs)] for c in o.outputs])
            no_eos.append([c.finish_reason == "length" for c in o.outputs])

        st = time.time()
        rewards, oracle_infos = self.oracle.get_reward(
            [p for p in prompts for _ in range(G)], tree.flatten(cand), [r for r in references for _ in range(G)])
        info["actor/verify_time"] = time.time() - st
        correct = (rewards.reshape(len(prompts), G).numpy() > 0) & ~np.array(no_eos)
        P = len(prompts)

        final = np.zeros((P, G))
        offset = np.zeros((P, G))
        marks = [[None] * G for _ in range(P)]

        if a.baseline == "unlikely":
            corr = []
            for i in range(P):
                mlp = [float(np.mean(x)) if len(x) else 0.0 for x in rlogp[i]]
                final[i] = unlikely_rewards(correct[i], mlp, a.rank_penalty)
                ok = [j for j in range(G) if correct[i][j]]
                if len(ok) >= 3:  # does the likelihood rank follow length? (Spearman over correct rollouts)
                    x = np.argsort(np.argsort([mlp[j] for j in ok]))
                    y = np.argsort(np.argsort([len(rids[i][j]) for j in ok]))
                    if x.std() > 0 and y.std() > 0:
                        corr.append(float(np.corrcoef(x, y)[0, 1]))
            info["actor/logp_len_rank_corr"] = float(np.mean(corr)) if corr else 0.0

        elif a.baseline == "outcome":
            final = correct.astype(float)
            n_ans, unmatched = [], 0
            for i in range(P):
                keys = []
                for j in range(G):
                    if correct[i][j]:
                        keys.append("<correct>")
                    else:
                        span = last_boxed_span(cand[i][j])
                        keys.append(norm_answer(cand[i][j][span[0]:span[1]]) if span else "<none>")
                offset[i] = a.bonus_coef * batch_bonus(keys, correct[i])
                n_ans.append(len(set(keys)))
                if a.answer_mask:
                    for j in range(G):
                        marks[i][j] = self.answer_token_marks(cand[i][j], rids[i][j])
                        unmatched += marks[i][j] is None
            info["actor/distinct_answers"] = float(np.mean(n_ans))
            info["actor/bonus_mean"] = float(offset.mean())
            info["actor/answer_mask_unmatched"] = unmatched

        else:  # polyepo / darling: judge every untruncated rollout of problems with a correct rollout
            st = time.time()
            jobs = {(i, j): self.pool.submit(self.judge_type, prompts[i], cand[i][j])
                    for i in range(P) if correct[i].any() for j in range(G) if not no_eos[i][j]}
            types = [[jobs[(i, j)].result() if (i, j) in jobs else None for j in range(G)] for i in range(P)]
            info["actor/judge_time"] = time.time() - st
            info["actor/judged"] = len(jobs)
            clusters = [[t if t in self.type_ids else None for t in row] for row in types]
            info["actor/judge_untyped"] = sum(t is not None and t not in self.type_ids for row in types for t in row)
            for i in range(P):
                if not correct[i].any():
                    continue
                if a.baseline == "polyepo":
                    final[i] = polyepo_advantages(correct[i], clusters[i], a.set_size)
                else:
                    final[i] = darling_rewards(correct[i], clusters[i], a.darling_floor)
            info["actor/types_per_problem"] = float(np.mean(
                [len({c for c in clusters[i] if c}) for i in range(P) if correct[i].any()] or [0]))
            info["actor/correct_types_per_problem"] = float(np.mean(
                [len({clusters[i][j] for j in range(G) if correct[i][j] and clusters[i][j]})
                 for i in range(P) if correct[i].any()] or [0]))
            with open(self.types_log, "a") as f:
                for i in range(P):
                    f.write(json.dumps({"step": self.n_steps, "problem": prompts[i], "type": types[i],
                                        "correct": [bool(c) for c in correct[i]],
                                        "reward": [round(float(x), 5) for x in final[i]]}) + "\n")

        lens = [len(x) for row in rids for x in row]
        info["actor/rewards"] = float(final.mean())
        info["actor/accuracy"] = float(correct.mean())
        info["actor/num_data"] = rewards.numel()
        info["actor/formatted"] = np.mean([x["formatted"] for x in oracle_infos])
        info["actor/response_tok_len"] = float(np.mean(lens))
        info["actor/no_eos_count"] = int(np.array(no_eos).sum())
        info["actor/mean_logp"] = float(np.mean([np.mean(x) for row in rlogp for x in row if len(x)]))
        self.n_steps += 1
        logging.info(f"actor [{a.baseline}] reward {final.mean():.3f}, accuracy {correct.mean():.3f}")

        trajectory_data = []
        for i in range(P):
            for j in range(G):
                n = len(rids[i][j])
                dense = [0.0] * n
                if marks[i][j] is not None:
                    dense[: max(n - 2, 0)] = [float(m) for m in marks[i][j][: max(n - 2, 0)]]
                if n >= 2:
                    dense[-2] = float(offset[i][j])
                dense[-1] = float(final[i][j])
                trajectory_data.append(TrajectoryData(
                    prompt=prompts[i], prompt_ids=ptok[i][j], response=cand[i][j], response_ids=rids[i][j],
                    response_logprobs=rlogp[i][j], rewards=dense,
                    loss_mask=not no_eos[i][j] if a.ignore_no_eos else True, info=info))
        return self.ipc_client.serialize_ipc(trajectory_data)


class BaselineLearner(tm.MindsetLearner):
    """Reads the side channel: rewards[-2] = advantage offset; rewards[:-2] == 1 marks answer tokens (outcome)."""

    def learning_step(self, trajectory):
        self._dense = trajectory["rewards"]
        try:
            return super().learning_step(trajectory)
        finally:
            self._dense = None

    def compute_monte_carlo_advantages(self, rewards, response_masks):
        adv = super().compute_monte_carlo_advantages(rewards, response_masks)
        d = getattr(self, "_dense", None)
        if d is not None and len(d) == adv.shape[0]:
            off = torch.tensor([float(r[-2]) if len(r) >= 2 else 0.0 for r in d], device=adv.device, dtype=adv.dtype)
            adv = adv + off
        return adv

    def get_completion_mask(self, attention_mask, prompt_id_lens):
        m = super().get_completion_mask(attention_mask, prompt_id_lens)
        d = getattr(self, "_dense", None)
        if self.args.baseline == "outcome" and self.args.answer_mask and d is not None and len(d) == m.shape[0]:
            for i, (r, pl) in enumerate(zip(d, prompt_id_lens)):
                for t, v in enumerate(r[:-2]):
                    if v == 1.0:
                        m[i, pl + t] = False
        return m

    # ---- resumable checkpoints -------------------------------------------------------------------------------------
    # Oat's own resume_dir only reloads the model (its data resume is a TODO, steps restart at 0 and --rnd-seed draws
    # a new data order). run() below is Oat's PolicyLearnerBase.run loop with those pieces filled in.

    def _resume_state(self):
        return {"steps": self.steps, "query_step": int(self.query_step), "prompt_consumed": int(self.prompt_consumed),
                "seed": int(self.prompts_dataloader.sampler.seed), "pi_beta_version": int(self.pi_beta_version)}

    def _save_resume(self):
        tag = "step_{:05d}".format(self.steps)
        d = os.path.join(self.save_path, "resume")
        self.strategy.save_ckpt(self.model.model, d, tag=tag, max_num=self.args.ckpt_keep, max_mem=10**6)
        if self.strategy.is_rank_0():
            with open(os.path.join(d, tag, "learner_state.json"), "w") as f:
                json.dump(self._resume_state(), f)
            with open(os.path.join(d, "latest_state"), "w") as f:  # written last: points at a complete checkpoint
                f.write(tag)
        dist.barrier()
        logging.info(f"resume checkpoint {tag} saved")

    def _load_resume(self, path):
        path = path.rstrip("/")
        if os.path.exists(os.path.join(path, "latest_state")):
            tag = open(os.path.join(path, "latest_state")).read().strip()
        else:
            path, tag = os.path.dirname(path), os.path.basename(path)
        self.strategy.load_ckpt(self.model.model, path, tag)
        st = json.load(open(os.path.join(path, tag, "learner_state.json")))
        self.prompts_dataloader.sampler.seed = st["seed"]
        self.query_step, self.prompt_consumed = st["query_step"], st["prompt_consumed"]
        self.pi_beta_version = st["pi_beta_version"]
        self.sync_params_to_actors()  # actors still hold the initial weights
        logging.info(f"resumed from {path}/{tag}: {st}")
        return st["steps"]

    def run(self):
        a = self.args
        self._init(a, self.actors)
        done = self._load_resume(a.resume_from) if a.resume_from else 0
        self.steps = 0
        early_stop = False
        self.start_time = time.time()
        self.actor_info = {}
        train_info = {}
        if not done and not self.strategy.args.debug:
            self.eval_and_log({}, eval=True, save=False)
        self.steps = 1
        self.gradient_update_st = time.time()
        n_seen = 0  # batches walked over, including the ones skipped on resume
        early_stop = bool(done) and self.get_current_query() > a.max_queries  # resumed from the final step
        for p_ep in range(a.num_prompt_epoch):
            self.prompts_dataloader.sampler.set_epoch(p_ep)
            bar = tqdm(range(len(self.prompts_dataloader)), desc=f"Prompt epoch [{p_ep + 1}/{a.num_prompt_epoch}]",
                       disable=not self.strategy.is_rank_0())
            for processed_prompts, raw_prompts, refs in self.prompts_dataloader:
                if early_stop:
                    break
                n_seen += 1
                logging.info(f"batch {n_seen}{' (skipped)' if n_seen <= done else ''}: {raw_prompts[0][-90:]!r}")
                bar.update()
                if n_seen <= done:  # trained on before the checkpoint
                    self.steps += 1
                    continue
                feedback_data, self.actor_info = self.collector.collect_feedback(
                    raw_prompts, processed_prompts, refs, self._same_actor_group)
                dist.barrier()
                if feedback_data is None:
                    continue
                self.prompt_consumed += len(feedback_data)
                self.process_feedback_data(feedback_data)
                if self.steps % self.update_interval == 0:
                    self._pre_learning()
                    train_info = self.learn(self.steps // self.update_interval)
                    self._post_learning()
                    if (self.steps // self.update_interval) % a.sync_params_every == 0:
                        self.sync_params_to_actors()
                    if (self.steps // self.update_interval) % a.buffer_clear_every == 0:
                        self.pi_buffer.clear()
                    self.eval_and_log(train_info)
                    if a.ckpt_every > 0 and self.steps % a.ckpt_every == 0:
                        self._save_resume()
                self.steps += 1
                if self.get_current_query() > a.max_queries:
                    early_stop = True
            self.prompt_epoch = p_ep + 1
        self.eval_and_log(train_info, eval=True, save=True)
        if self.strategy.is_rank_0():
            self._wandb.finish() if self._wandb else None
            lp.stop()


if __name__ == "__main__":
    args: BaselineArgs = get_default_args(BaselineArgs)
    args.algo = "PPO"
    args.online_evaluation = True
    args = default_args_validation(args)
    tz.args = args
    program, local_resources = get_program(args, learner_cls=BaselineLearner, actor_cls=BaselineActor)
    lp.launch(program, launch_type=args.launch_type, local_resources=local_resources, terminal="current_terminal")
