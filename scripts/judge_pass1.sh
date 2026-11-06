#!/bin/bash
# Wrap-up: single judge pass over all 83 questions for every pipeline (sequential to respect rate limit)
cd "$(dirname "$0")/.."
for p in naive contextual crag crag2 graphrag; do
  LLM_BACKEND=nim QSET=v2 JUDGE_OWNER=1 .venv/bin/python -u scripts/judge_nim.py $p 1
  n=$(wc -l < results/nim/judge_$p.jsonl)
  echo "$(date '+%F %H:%M IST'): NIM judge pass 1 done for $p ($n verdict lines, 83 questions)." >> results/PROGRESS.txt
  git add results/nim/judge_$p.jsonl results/PROGRESS.txt && git commit -qm "results: NIM judge pass 1 for $p (83 questions)" && git push -q
done
echo ALLDONE
