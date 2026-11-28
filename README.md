# Multitudes

- [ ] Implement the strategy labeling pipeline
  - [x] Collect the dataset from https://arxiv.org/pdf/2605.09292
  - [ ] Evaluate Qwen-2.5 Base and RL finetuned models

Roadmap: https://claude.ai/artifact/FSacWUNrG1pif4oPNqsng4

## Strategy labeling pipeline

Data is the Beyond Accuracy benchmark (Yang et al. 2026, arXiv 2605.09292): 80 AMC/AIME problems, AoPS strategy
families per problem, and 924 frontier-model strategies coded with human adjudication. It is not committed; download it
into `data/beyond_accuracy/`:

```bash
pip install kagglehub openpyxl
python -c "import kagglehub,shutil; p=kagglehub.dataset_download('mathstrategies/math-strategy-diversity-evaluation-framework'); shutil.copytree(p,'data/beyond_accuracy',dirs_exist_ok=True)"
```

| Step | Script | Output |
|---|---|---|
| Prepare | `src/00_prepare.py` | `data/processed/{problems,references,gold_coding}.jsonl` |
| Judge check | `scripts/judge_check.sh` (runs `src/01_judge_check.py`) | `out/judge_check/<judge>.txt`, `.jsonl` |

`prompts/` holds the paper's strategy-coding prompt and 4-shot examples, copied from
https://github.com/Emily2021Yang/math-strategy-diversity-eval (MIT).
