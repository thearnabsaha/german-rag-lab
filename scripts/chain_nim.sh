#!/bin/bash
# NIM run: generation for 4 pipelines (indexes unchanged), then 3-trial judging. Resumable.
cd "$(dirname "$0")/.."; export LLM_BACKEND=nim
for p in naive contextual crag graphrag; do
  for i in 1 2 3; do .venv/bin/python -u scripts/eval_e2e.py $p && break; sleep 30; done
  echo "$(date '+%F %H:%M IST'): NIM generation finished for $p ($(wc -l < results/nim/e2e_$p.jsonl)/48 answers)." >> results/PROGRESS.txt
done
for p in naive contextual crag graphrag; do
  for i in 1 2 3; do .venv/bin/python -u scripts/judge_nim.py $p 3 && break; sleep 30; done
  echo "$(date '+%F %H:%M IST'): NIM judging (3 trials) finished for $p ($(wc -l < results/nim/judge_$p.jsonl) verdicts)." >> results/PROGRESS.txt
done
