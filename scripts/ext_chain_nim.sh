#!/bin/bash
# Extension run on questions_v2 (83 = original 48 + 35 new) for all pipelines + crag2, then judging passes. Resumable.
cd "$(dirname "$0")/.."; export LLM_BACKEND=nim QSET=v2
for p in crag2 naive contextual; do
  for i in 1 2 3; do .venv/bin/python -u scripts/eval_e2e.py $p && break; sleep 30; done
  echo "$(date '+%F %H:%M IST'): NIM generation on 83-question set finished for $p ($(wc -l < results/nim/e2e_$p.jsonl) answers)." >> results/PROGRESS.txt
done
# crag/graphrag: wait for the original-48 chain (scripts/chain_nim.sh) to release them, then extend
while pgrep -f "scripts/chain_nim.sh" >/dev/null; do sleep 60; done
for p in crag graphrag; do
  for i in 1 2 3; do .venv/bin/python -u scripts/eval_e2e.py $p && break; sleep 30; done
  echo "$(date '+%F %H:%M IST'): NIM generation on 83-question set finished for $p ($(wc -l < results/nim/e2e_$p.jsonl) answers)." >> results/PROGRESS.txt
done
export JUDGE_OWNER=1
for T in 1 2 3; do for p in naive contextual crag crag2 graphrag; do
  for i in 1 2 3; do .venv/bin/python -u scripts/judge_nim.py $p $T && break; sleep 30; done
  echo "$(date '+%F %H:%M IST'): NIM judge pass $T/3 done for $p ($(grep -c '"parsed": true' results/nim/judge_$p.jsonl) parsed verdicts)." >> results/PROGRESS.txt
done; done
