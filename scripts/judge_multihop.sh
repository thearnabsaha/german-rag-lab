#!/bin/bash
# Wrap-up (time-boxed): after naive pass 1 on all 83, judge only the 25 multi-hop questions (m01-m25) for the other pipelines.
cd "$(dirname "$0")/.."
while pgrep -f "judge_nim.py naive" >/dev/null; do sleep 20; done
for p in contextual crag2 crag graphrag; do
  LLM_BACKEND=nim QSET=v2 JUDGE_OWNER=1 JUDGE_PREFIX=m .venv/bin/python -u scripts/judge_nim.py $p 1
  echo "$(date '+%F %H:%M IST'): NIM judge pass 1 on multi-hop subset (25) done for $p." >> results/PROGRESS.txt
  git add results/nim/judge_$p.jsonl results/PROGRESS.txt && git commit -qm "results: NIM judge pass 1 for $p (multi-hop subset)" && git push -q
done
echo ALLDONE
