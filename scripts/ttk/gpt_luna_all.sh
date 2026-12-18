#!/bin/bash
# Dec 17: final Luna labels (names hidden) for the remaining paper models. User OK'd Luna (~$9).
cd /data/szp6118/Multitudes
PY=/data/szp6118/conda-envs/cbd/bin/python
$PY src/ttk/gpt_judge.py label --judge gpt-6-luna --mask-names --models sft,base,C,C2,A2,UL,OB --cap 15
$PY src/ttk/gpt_judge.py report --judge gpt-6-luna --mask-names --models grpo,sft,A,A2,B,C,C2,UL,OB,base
echo DONE
