# German RAG Research Lab

This project compares four RAG pipelines on real German public documents (28 German Wikipedia articles on immigration, administration and tax, split into 229 chunks). It uses 48 agent-written, source-verified questions, runs fully locally on a CPU, and uses only free/open models.

| Pipeline | Idea | Paper |
|---|---|---|
| naive | dense e5-small top-5 → generate | Lewis et al. 2020 |
| contextual | LLM chunk contexts + BM25/dense hybrid (RRF) + cross-encoder rerank | Anthropic, *Contextual Retrieval*, 2024 |
| crag | retrieval grader → rewrite / abstain | Yan et al. 2024 (CRAG); Asai et al. 2023 (Self-RAG) |
| graphrag | spaCy entity graph + Louvain communities + summaries (simplified) | Edge et al. 2024 |

Generator: `qwen2.5:1.5b`. Judge: `llama3.2:1b`. Indexing LLM: `qwen2.5:0.5b` (all via Ollama). Vector store: FAISS.

**Headline (n=48):** hybrid BM25+dense retrieval scored best (MRR@10 0.955 vs dense 0.920). End to end, none of the advanced pipelines clearly beat naive RAG, and the 1B judge proved unreliable. See **[RESULTS.md](RESULTS.md)** for all tables, limitations and reproduce commands, and **[DECISIONS.md](DECISIONS.md)** for design choices and trade-offs.

Layout: `scripts/` (download, contextualize, build_graph, eval_retrieval, eval_e2e, summarize, run_all.sh), `src/` (chunking, retrieval, pipelines, llm, metrics), `data/` (frozen corpus, chunks, questions, contexts, graph), `results/`.

No API keys are needed. `.env.example` holds only optional placeholders, and `.env` is git-ignored.

## Reproduce the NIM run (phase 2)
```bash
export NVIDIA_API_KEY=...            # never commit; see .env.example
source .venv/bin/activate
LLM_BACKEND=nim QSET=v2 python scripts/eval_e2e.py naive   # also: contextual crag crag2 graphrag (resumable)
LLM_BACKEND=nim QSET=v2 JUDGE_OWNER=1 python scripts/judge_nim.py naive 1   # JUDGE_PREFIX=m restricts judging to the multi-hop subset
python scripts/summarize_nim.py      # -> results/nim/e2e_table.md, summary.json
python scripts/qdrant_vs_faiss.py    # -> results/qdrant_vs_faiss.json
```
Wrap-up chains used: `scripts/judge_pass1.sh`, `scripts/judge_multihop.sh`. Common-subset judge table: `python scripts/common_subset.py` -> results/nim/common_subset.md
