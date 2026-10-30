#!/usr/bin/env bash
# what was actually run in the background on the box (sequential to avoid self-contention)
cd "$(dirname "$0")/.."; PY=".venv/bin/python -u"
$PY scripts/eval_retrieval.py > results/eval_retrieval_baselines.log 2>&1
$PY scripts/contextualize.py > results/contextualize.log 2>&1
$PY scripts/eval_retrieval.py > results/eval_retrieval_contextual.log 2>&1
$PY scripts/build_graph.py 15 > results/build_graph.log 2>&1
for p in naive contextual crag graphrag; do $PY scripts/eval_e2e.py $p > results/e2e_$p.log 2>&1; done
echo CHAIN_DONE > results/chain.done
