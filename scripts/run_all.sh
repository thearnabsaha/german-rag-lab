#!/usr/bin/env bash
# Full reproduction (assumes Ollama on :11435 with qwen2.5:1.5b and llama3.2:1b pulled)
set -e; cd "$(dirname "$0")/.."; PY=.venv/bin/python
$PY scripts/download_corpus.py && $PY src/chunking.py
$PY scripts/contextualize.py
$PY scripts/build_graph.py 15
$PY scripts/eval_retrieval.py
for p in naive contextual crag graphrag; do $PY scripts/eval_e2e.py $p; done
$PY scripts/summarize.py
