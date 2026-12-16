"""The strategy judge, shared by 01 (checked against Beyond Accuracy's gold labels) and 03 (labels our models'
solutions), so both build the coding prompt the same way.

Coding uses the paper's own prompt and 4-shot examples (prompts/, from their MIT-licensed repo). Prompt variants:
  paper   their prompt unchanged: return only the JSON
  reason  the same, but the judge may first compare the core move with each reference in a few lines
  strict  reason, plus an explicit novel rule: on the full check, the paper prompt called 122 of 123 gold-novel
          strategies an existing one (mostly s1), while agreeing on 83% of the known ones"""
import json
import os
import re

import pandas as pd

from common import ROOT

JUDGE = "/data/szp6118/hf_cache/Qwen3-30B-A3B-Instruct-2507"
REF_FIELDS = ["strategy_id", "strategy_name", "method_summary", "key_steps", "final_answer"]
REASON_SUFFIX = ("\n\nBefore the JSON, write at most 6 short lines: name the generated strategy's core move, then say "
                 "for each reference strategy whether it uses the same core move. Then output the JSON object.")
STRICT_SUFFIX = REASON_SUFFIX + (
    " Assign a reference strategy_id only if the generated strategy uses that reference's core move. If no reference "
    "uses the same core move, assign novel, even when the final answer matches or a minor step is shared. Do not "
    "default to s1: the order of the reference strategies means nothing.")
CODING_MAX_TOKENS = {"paper": 400, "reason": 900, "strict": 900}

# the definition the paper gave models when asking for distinct strategies (src/prompts/prompt_multi.txt)
STRATEGY_DEFINITION = (
    "A distinct solution strategy is defined by the critical reasoning that determines the structural form of the "
    "solution and enables the problem to be solved. Critical reasoning refers to the key conceptual or representational "
    "move that transforms the problem into a solvable form. Differences in algebraic manipulation, computational order, "
    "or explanatory detail are not treated as distinct strategies if they rely on the same underlying reasoning "
    "structure.")
CONDENSE = (
    "Below is one solution to a competition math problem. Summarize the strategy it uses, in the same format as a "
    "catalog of solution strategies.\n\n" + STRATEGY_DEFINITION + "\n\n"
    "Describe only what this solution actually does, in its order, even where it is clumsy or wrong; do not fix it or "
    "add steps. Keep it concise. Return ONLY valid JSON:\n"
    '{{"strategy_name": "...", "method_summary": "...", "key_steps": ["...", "...", "..."], "final_answer": "..."}}\n\n'
    "Problem:\n{problem}\n\nSolution:\n{solution}\n")


# Stage 1: which shared strategy type (data/types/types.json, from 06_types.py) a whole solution uses. The type list
# comes first so every call shares one cached prefix.
TYPE_PROMPT = (
    "Strategy types:\n{types}\n\nBelow is a solution to a math problem.\n\nProblem:\n{problem}\n\nSolution:\n{solution}"
    "\n\n" + STRATEGY_DEFINITION + "\n\nWhich ONE strategy type is the critical reasoning move of this solution? Judge "
    "what the solution actually does, even if it is clumsy or wrong, not what would have been best. If the solution "
    "uses code, judge the method the code carries out. Return ONLY JSON: "
    '{{"type_id": "<one id from the list>", "fit": "good" | "partial" | "poor"}}')
TYPE_MAX_CHARS = 16000

# Hint-blind judging (Nov 28, out/stage2/hint_check.md): the λ 2 model learned to repeat its mindset hint's wording, and
# the judge partly labeled the wording. mask_hint_words() replaces the four hints' own phrases (data/stage2/
# mindset_texts.json) with "[method]" so the maths stays visible but the self-description doesn't; TYPE_PROMPT_BLIND
# adds a note to label the method that produces the answer. Used by src/mindset/rejudge_blind.py (eval) and
# train_mindset.py --blind_judge (training), so both judge the same way.
HINT_PHRASES = [  # longest first, so a full hint phrase is masked as one unit
    r"computing step[- ]by[- ]step using standard formulas", r"using (the )?standard formulas?", r"standard formulas?",
    r"listing or checking all (the )?possible cases( exhaustively)?",
    r"(list|listing|check|checking)( and| or)? (check|checking|list|listing)? ?(all )?(the )?possible cases( exhaustively)?",
    r"all possible cases( exhaustively)?", r"exhaustive(ly)?",
    r"placing the (figure|problem) (in|on|into) a coordinate (system|plane)( and using algebraic equations)?",
    r"(in|on|into) a coordinate (system|plane)", r"coordinate (system|plane)", r"(and )?using algebraic equations",
    r"partition(ing|ed|s)? (the problem |it |this problem )?into disjoint cases", r"disjoint cases",
    r"partition(ing|ed|s)?",
]
HINT_MASK = re.compile("|".join(f"(?:{p})" for p in HINT_PHRASES), re.IGNORECASE)
BLIND_NOTE = ("Note: the solver may have been told to use a particular method, and the solution may say it uses that "
              "method or add a section in that style (such as listing a few cases or setting up coordinates) that does "
              "not change how the answer is reached. Ignore such claims and sections. Label the method whose steps "
              "actually produce the final answer; ignore checks or verifications done after the answer is found.")
_KEY = "Judge what the solution actually does"
assert _KEY in TYPE_PROMPT
TYPE_PROMPT_BLIND = TYPE_PROMPT.replace(_KEY, BLIND_NOTE + " " + _KEY)


def mask_hint_words(text):
    return HINT_MASK.sub("[method]", text)


def has_hint_words(text):
    return HINT_MASK.search(text) is not None


# Option C (Dec 12): hints come from all 21 types ("Solve this by <phrase>." in data/types/types.json). Mask each
# instruction's own phrase (verbatim echoes) on top of the 4 original hints' phrases; single math words are kept, since
# a real recurrence or congruence must stay visible to the judge.
def _instruction_phrases():
    import json as _json
    from pathlib import Path as _P
    types = _json.load(open(_P(__file__).resolve().parents[1] / "data/types/types.json"))["types"]
    out = []
    for t in types:
        ph = t["instruction"].removeprefix("Solve this by ").rstrip(".")
        out.append(re.escape(ph).replace(r"\ ", r"\s+"))
    return sorted(out, key=len, reverse=True)


HINT_MASK_ALL = re.compile("|".join(f"(?:{p})" for p in _instruction_phrases() + HINT_PHRASES), re.IGNORECASE)


def mask_hint_words_all(text):
    return HINT_MASK_ALL.sub("[method]", text)


def has_hint_words_all(text):
    return HINT_MASK_ALL.search(text) is not None


def type_list(types):
    return "\n".join(f"- {t['id']}: {t['name']}. {t['definition']} Signs: {t['signs']}" for t in types)


def type_messages(types, problem, solution):
    return [{"role": "user", "content": TYPE_PROMPT.format(types=type_list(types), problem=problem,
                                                           solution=solution[-TYPE_MAX_CHARS:])}]


def parse_type(text, ids):
    d = parse(text, "type_id") or {}
    t = str(d.get("type_id", "")).strip()
    return (t if t in ids else ("invalid" if d else "parse_error")), d.get("fit")


def ref_view(r):
    """A reference family as the paper's coder saw it; the two notes only when present."""
    v = {k: r[k] for k in REF_FIELDS}
    for k in ("equivalent_notes", "coding_scope_note"):
        if r[k]:
            v[k] = r[k]
    return v


def steps(s):
    if isinstance(s, list):
        return s
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return s


def strategy_view(d, index="1"):
    """A generated strategy in the coding prompt's field names, from a row with generated_* keys."""
    return {
        "strategy_index": str(d.get("strategy_index", index)),
        "generated_strategy_name": d.get("generated_strategy_name", ""),
        "generated_method_summary": d.get("generated_method_summary", ""),
        "generated_key_steps": steps(d.get("generated_key_steps", [])),
        "generated_final_answer": d.get("generated_final_answer", ""),
    }


def load_examples(refs_by_pid):
    df = pd.read_csv(ROOT / "prompts" / "coding_examples_nshot.csv", dtype=str).fillna("")
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    examples = []
    for _, r in df.iterrows():
        examples.append({
            "example_id": r.example_id,
            "problem_id": r.Problem_ID,
            "problem": r.Problem,
            "generated_strategy": strategy_view({k: r[k] for k in r.index}),
            "reference_strategies_for_this_problem": refs_by_pid[r.Problem_ID],
            "correct_coding": {k: r[k] for k in ("assigned_strategy_id", "strategy_match_confidence",
                                                 "strategy_valid", "validity_confidence", "result_correct")},
        })
    return examples


class Coder:
    """Builds coding prompts: the paper's template with its 4-shot examples, one item per call."""

    def __init__(self, refs_by_pid, variant="paper"):
        assert variant in CODING_MAX_TOKENS, variant
        self.refs_by_pid, self.variant = refs_by_pid, variant
        self.examples = load_examples(refs_by_pid)
        self.template = (ROOT / "prompts" / "strategy_coding_prompt.txt").read_text()
        self.examples_json = json.dumps(self.examples, ensure_ascii=False, indent=2)
        self.max_tokens = CODING_MAX_TOKENS[variant]

    def messages(self, problem_id, problem, strategy):
        item = {"problem_id": problem_id, "problem": problem, "generated_strategy": strategy,
                "reference_strategies_for_this_problem": self.refs_by_pid[problem_id]}
        text = (self.template.replace("{{examples_json}}", self.examples_json)
                .replace("{{coding_item_json}}", json.dumps(item, ensure_ascii=False, indent=2)))
        if self.variant == "reason":
            text += REASON_SUFFIX
        elif self.variant == "strict":
            text += STRICT_SUFFIX
        return [{"role": "user", "content": text}]


_BAD_ESCAPE = re.compile(r'(\\\\)|\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})')


def parse(text, key):
    """The last JSON object in text that has `key`, or None. Judges write LaTeX inside JSON strings, so on failure a
    lone backslash (\\sqrt) is escaped and decoding retried; raw_decode copes with braces inside strings (\\frac{1}{2})."""
    dec = json.JSONDecoder()
    for t in (text, _BAD_ESCAPE.sub(lambda m: m.group(1) or "\\\\", text)):
        for i in reversed([i for i, c in enumerate(t) if c == "{"]):
            try:
                d, _ = dec.raw_decode(t, i)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict) and key in d:
                return d
    return None


def make_llm(path, max_model_len):
    """One judge split over every visible GPU. Qwen3.5 checkpoints are vision-language; load the text model only."""
    from vllm import LLM
    tp = len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(","))
    extra = {"language_model_only": True} if "Qwen3.5" in path else {}
    return LLM(path, max_model_len=max_model_len, gpu_memory_utilization=0.9, enable_prefix_caching=True,
               tensor_parallel_size=tp, **extra)


def chat(llm, path, prompts, max_tokens):
    """Greedy chat completions; Qwen3.5 thinks by default, so turn that off to keep answers short."""
    from vllm import SamplingParams
    kw = {"chat_template_kwargs": {"enable_thinking": False}} if "Qwen3.5" in path else {}
    outs = llm.chat(prompts, SamplingParams(temperature=0.0, max_tokens=max_tokens), **kw)
    return [o.outputs[0].text for o in outs]
