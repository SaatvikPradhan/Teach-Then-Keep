"""E2: Dr. GRPO from the Idea 1 SFT model with a bonus for correct answers the policy itself finds unlikely
(after "Rewarding the Unlikely", He et al. 2025). No hints, no judge: nothing in the reward reads strategy labels or
wording, so there is no judge to game.

Per problem, among its G rollouts, the correct (and untruncated) ones are ranked by mean token log-probability under
the sampling policy (temperature 1, the logprobs vLLM returns), least likely first:
    r = 1 + lambda * (1 - rank / (k - 1))      for k >= 2 correct rollouts (least likely gets 1 + lambda, most likely 1)
    r = 1 + lambda / 2                          for k == 1 (same mean bonus as any group, so hard problems get no extra)
    r = 0                                       incorrect or truncated
Mean over tokens (not the sum) so a longer answer is not "unlikely" just for being long; actor/len_rank_corr logs
whether the bonus still tracks length.

Everything else is train_mindset.py with --num_mindsets 0 (Saatvik's Stage 2 / Idea 1 recipe); run through
src/mindset/run_oat.py --script src/baselines/train_unlikely.py (scripts/baselines/rl.sh)."""
import logging
import time
from dataclasses import dataclass

import numpy as np
import tree
from oat.args import default_args_validation, get_default_args
from oat.interface import get_program, lp
from oat.types import TrajectoryData

import train_mindset as tm
import train_zero_math as tz


@dataclass
class UnlikelyArgs(tm.MindsetArgs):
    unlikely_lambda: float = 0.5


def unlikely_rewards(correct, mean_logp, lam):
    """Rewards for one group: correct (bool list), mean_logp (float list)."""
    r = np.zeros(len(correct))
    ok = [j for j, c in enumerate(correct) if c]
    if len(ok) == 1:
        r[ok[0]] = 1 + lam / 2
    elif ok:
        order = sorted(ok, key=lambda j: mean_logp[j])  # least likely first
        for rank, j in enumerate(order):
            r[j] = 1 + lam * (1 - rank / (len(ok) - 1))
    return r


class UnlikelyActor(tm.MindsetActor):
    def step(self, prompts, formatted_prompts, references=None):
        assert not self.eval_mode and not self.args.num_mindsets
        info, G, lam = {}, self.args.num_samples, self.args.unlikely_lambda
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

        final = np.zeros((len(prompts), G))
        bonus, corr = [], []
        for i in range(len(prompts)):
            mlp = [float(np.mean(lp_)) if len(lp_) else 0.0 for lp_ in rlogp[i]]
            final[i] = unlikely_rewards(list(correct[i]), mlp, lam)
            ok = [j for j in range(G) if correct[i][j]]
            bonus += [final[i][j] - 1 for j in ok]
            if len(ok) >= 3:  # does the bonus follow length? (Spearman, bonus vs response length)
                b = np.argsort(np.argsort([final[i][j] for j in ok]))
                l_ = np.argsort(np.argsort([len(rids[i][j]) for j in ok]))
                if b.std() > 0 and l_.std() > 0:
                    corr.append(float(np.corrcoef(b, l_)[0, 1]))
        lens = [len(x) for row in rids for x in row]
        info["actor/rewards"] = float(final.mean())
        info["actor/accuracy"] = float(correct.mean())
        info["actor/num_data"] = rewards.numel()
        info["actor/formatted"] = np.mean([x["formatted"] for x in oracle_infos])
        info["actor/response_tok_len"] = float(np.mean(lens))
        info["actor/correct_tok_len"] = float(np.mean([len(rids[i][j]) for i in range(len(prompts)) for j in range(G)
                                                       if correct[i][j]] or [0]))
        info["actor/no_eos_count"] = int(np.array(no_eos).sum())
        info["actor/unlikely_bonus_mean"] = float(np.mean(bonus)) if bonus else 0.0
        info["actor/len_rank_corr"] = float(np.mean(corr)) if corr else 0.0
        info["actor/mean_logp"] = float(np.mean([np.mean(x) for row in rlogp for x in row if len(x)]))
        self.n_steps += 1
        logging.info(f"actor reward {final.mean():.3f}, accuracy {correct.mean():.3f}, "
                     f"len-rank corr {info['actor/len_rank_corr']:+.2f}")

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


if __name__ == "__main__":
    args: UnlikelyArgs = get_default_args(UnlikelyArgs)
    args.algo = "PPO"
    args.online_evaluation = True
    args = default_args_validation(args)
    tz.args = args
    program, local_resources = get_program(args, learner_cls=tm.MindsetLearner, actor_cls=UnlikelyActor)
    lp.launch(program, launch_type=args.launch_type, local_resources=local_resources, terminal="current_terminal")
