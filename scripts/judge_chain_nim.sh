#!/bin/bash
# Judge in passes: trial 0 for every pipeline first, then trials 1 and 2 (so a usable 1-trial result exists early). Waits for generation files.
cd "$(dirname "$0")/.."; export LLM_BACKEND=nim JUDGE_OWNER=1
for T in 1 2 3; do for p in naive contextual crag graphrag; do
  until [ -f results/nim/e2e_$p.jsonl ] && [ "$(wc -l < results/nim/e2e_$p.jsonl)" -ge 48 ]; do sleep 60; done
  for i in 1 2 3; do .venv/bin/python -u scripts/judge_nim.py $p $T && break; sleep 30; done
  echo "$(date '+%F %H:%M IST'): NIM judge pass $T/3 done for $p ($(grep -c '"parsed": true' results/nim/judge_$p.jsonl) parsed verdicts)." >> results/PROGRESS.txt
done; done
