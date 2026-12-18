#!/bin/bash
# Dec 17 (done): (1) Luna labels for A, names hidden. (2) Sol on the 200 human-audit answers + 300 random (A,B).
cd /data/szp6118/Multitudes
PY=/data/szp6118/conda-envs/cbd/bin/python
$PY src/ttk/gpt_judge.py label --judge gpt-6-luna --mask-names --models A --cap 4.6
$PY src/ttk/gpt_judge.py label --judge gpt-6.2-sol --mask-names --models A,B --only out/audit2/key.jsonl --cap 3
$PY src/ttk/gpt_judge.py label --judge gpt-6.2-sol --mask-names --models A,B --limit 300 --cap 5
$PY src/ttk/gpt_judge.py report --judge gpt-6-luna --mask-names --models grpo,B,A
echo DONE
