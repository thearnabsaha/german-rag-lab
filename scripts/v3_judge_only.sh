#!/bin/bash
# Phase 3 resume: 1-trial judge only (generation already 67/67). Resumable. Usage: scripts/v3_judge_only.sh <pipeline>
cd "$(dirname "$0")/.."; p=$1; export LLM_BACKEND=nim QSET=v3 NIM_RPM=${NIM_RPM:-7} JUDGE_OWNER=1 JUDGE_WORKERS=${JUDGE_WORKERS:-4}
for i in 1 2 3 4 5; do .venv/bin/python -u scripts/judge_nim.py $p 1 && [ "$(grep -c '"parsed": true' results/nim_v3/judge_$p.jsonl)" -ge 67 ] && break; sleep 30; done
echo "$(date '+%F %H:%M IST'): v3 judge finished for $p ($(grep -c '"parsed": true' results/nim_v3/judge_$p.jsonl) parsed verdicts)." >> results/PROGRESS.txt
( flock 9; git add results/nim_v3/judge_$p.jsonl results/PROGRESS.txt && git commit -qm "data(results): v3 judge verdicts for $p" && git push -q ) 9>/tmp/grl_git.lock
