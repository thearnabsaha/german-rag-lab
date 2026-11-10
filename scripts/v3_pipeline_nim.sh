#!/bin/bash
# Phase 3: generation + 1-trial judge for one pipeline on the frozen hard set v3. Resumable. Usage: scripts/v3_pipeline_nim.sh <pipeline>
cd "$(dirname "$0")/.."; p=$1; export LLM_BACKEND=nim QSET=v3 NIM_RPM=${NIM_RPM:-7}
for i in 1 2 3; do .venv/bin/python -u scripts/eval_e2e.py $p && break; sleep 30; done
echo "$(date '+%F %H:%M IST'): v3 generation finished for $p ($(wc -l < results/nim_v3/e2e_$p.jsonl)/67 answers)." >> results/PROGRESS.txt
( flock 9; git add results/nim_v3/e2e_$p.jsonl results/PROGRESS.txt && git commit -qm "data(results): v3 generation for $p" && git push -q ) 9>/tmp/grl_git.lock
export JUDGE_OWNER=1 JUDGE_WORKERS=4
for i in 1 2 3; do .venv/bin/python -u scripts/judge_nim.py $p 1 && break; sleep 30; done
echo "$(date '+%F %H:%M IST'): v3 judge finished for $p ($(grep -c '"parsed": true' results/nim_v3/judge_$p.jsonl) parsed verdicts)." >> results/PROGRESS.txt
( flock 9; git add results/nim_v3/judge_$p.jsonl results/PROGRESS.txt && git commit -qm "data(results): v3 judge verdicts for $p" && git push -q ) 9>/tmp/grl_git.lock
