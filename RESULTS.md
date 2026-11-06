# RESULTS: German RAG Research Lab

All numbers below were copied from output files produced by runs on 2026-11-02 (IST). Raw files: `results/retrieval_contextual.json`, `results/e2e_*.jsonl` (one line per question with answer, ranked chunks, judge verdict and latency), `results/e2e_summary.{json,csv}`, `results/e2e_plot.png`.

## Setup
- **Corpus:** 28 German Wikipedia articles (immigration/admin/tax topics), each truncated to its first 6,000 chars → **229 chunks** (≤1,000 chars, 150-char overlap, 183,766 chars in total).
- **Questions:** **48** German factoid questions with reference answers and gold chunks, written by the agent (an LLM) from the chunk text. Each question's verbatim evidence string was machine-checked against its gold chunk. They cover 24 of the 28 docs.
- **Embeddings:** intfloat/multilingual-e5-small (FAISS IndexFlatIP). **Reranker:** cross-encoder/mmarco-mMiniLMv2-L12-H384-v1. **BM25:** rank_bm25 with the NLTK Snowball German stemmer.
- **LLMs (local Ollama 0.40.13, CPU only, temp 0, seed 42):** generator `qwen2.5:1.5b` (also the CRAG grader/rewriter); indexing LLM `qwen2.5:0.5b` (contextual chunk contexts, GraphRAG community summaries); judge `llama3.2:1b`. No paid APIs were used, and no Groq/Gemini key was available.
- **Hardware:** shared box with 8 vCPU, 16 GB RAM, no GPU, Python 3.13.5. Other agents' LLM servers were running at the same time (load average 10–25).
- **GraphRAG index:** 887 entity nodes, 5,920 co-occurrence edges, 17 Louvain communities, 15 LLM summaries.

## 1. Retrieval only (48 questions, no LLM at query time)
| System | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 | p95 latency |
|---|---|---|---|---|---|---|
| BM25, no stemming | 0.750 | 0.938 | 0.979 | 0.837 | 0.818 | 0 ms |
| BM25 + Snowball stemming | 0.833 | 0.979 | 1.000 | 0.892 | 0.853 | 0 ms |
| Dense e5-small | 0.854 | 0.979 | 1.000 | 0.920 | 0.888 | 1155 ms |
| Hybrid (RRF) | 0.917 | 1.000 | 1.000 | 0.955 | 0.904 | 1144 ms |
| Hybrid + rerank | 0.917 | 1.000 | 1.000 | 0.955 | 0.910 | 3573 ms |
| Contextual hybrid (RRF) | 0.896 | 1.000 | 1.000 | 0.936 | 0.891 | 1228 ms |
| Contextual hybrid + rerank | 0.875 | 1.000 | 1.000 | 0.931 | 0.888 | 3690 ms |

95% bootstrap CIs are in the JSON. With n=48, differences of a few points fall inside them.

## 2. End-to-end, four pipelines (same 48 questions, same generator and judge)
| Pipeline | n | Recall@5 | MRR@10 | Judge correct (95% CI) | Judge faithful | Token-F1 (95% CI) | Evidence in answer | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|
| naive | 48 | 0.979 | 0.920 | 0.417 (0.27–0.54) | 0.542 | 0.419 (0.35–0.49) | 0.750 | 7.9 | 10.2 |
| contextual | 48 | 1.000 | 0.931 | 0.271 (0.15–0.40) | 0.354 | 0.442 (0.37–0.51) | 0.750 | 8.4 | 23.4 |
| crag | 48 | 0.979 | 0.876 | 0.312 (0.19–0.44) | 0.479 | 0.394 (0.32–0.47) | 0.667 | 10.2 | 13.2 |
| graphrag | 48 | 0.958 | 0.856 | 0.354 (0.21–0.48) | 0.479 | 0.404 (0.33–0.48) | 0.688 | 6.2 | 8.4 |

- *Judge correct / faithful* = binary verdicts from llama3.2:1b. *Token-F1* = against the reference answer. *Evidence in answer* = the verbatim gold evidence string appears in the generated answer (deterministic). *Latency* = full pipeline including all LLM calls.
- CRAG: the grader marked at least one of the top 5 chunks relevant for every question (4.23 relevant on average), so the query-rewrite branch **never fired** (0 rewrites). There were 2 "Ich weiß es nicht" answers. Judge JSON parse failures: 1 of 192.

## Findings
1. **Hybrid (BM25+dense, RRF) gave the best retrieval** (R@1 0.917, MRR 0.955). Snowball stemming improved BM25 (R@1 0.750 → 0.833).
2. **Contextual Retrieval did not beat plain hybrid** on this set (MRR 0.936 vs 0.955), and the reranker added nothing at the top. The likely cause is weak 0.5B-generated contexts and a near-ceiling question set.
3. **End-to-end, no advanced pipeline clearly beat naive RAG.** Naive had the highest judge correctness (0.417) and the joint-highest evidence-in-answer (0.750, tied with contextual). Contextual had the highest token-F1 (0.442). All bootstrap CIs overlap heavily.
4. **The 1B judge is unreliable.** In 18–25 of 48 answers per pipeline, the answer contains the exact gold evidence but the judge marked it incorrect. Judge agreement with the deterministic evidence check was only 0.44–0.60. Treat judge scores as indicative only; the deterministic metrics are more trustworthy here.

## Reproduce
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python -m spacy download de_core_news_sm
OLLAMA_HOST=127.0.0.1:11435 ollama serve &   # then: ollama pull qwen2.5:1.5b qwen2.5:0.5b llama3.2:1b (with OLLAMA_HOST set)
bash scripts/run_all.sh        # corpus → chunks → contexts → graph → retrieval eval → 4 e2e runs → summary
```
Wikipedia content changes over time. The exact texts used are frozen in `data/raw/corpus.json` (with revids), so skip `download_corpus.py` to reproduce exactly.

## Runtime (wall clock, under contention)
Context generation for 229 chunks took 592 s. Retrieval eval took a few minutes. Summed pipeline latency over 48 questions (judge excluded) was naive 6.2 min, contextual 9.5, CRAG 9.1 and GraphRAG 5.3. The last e2e result file was written at 15:29 IST.

## Limitations (honest)
- **Small, agent-authored question set (48).** The questions are factoid and lexically close to the source, so retrieval is near ceiling and BM25 is favoured. No human annotation.
- **Reduced corpus:** 6k chars per article and 28 articles. Official government sites (make-it-in-germany.com) blocked scraping (bot-protection page), so only Wikipedia was used.
- **Tiny local models:** a 1.5B generator, a 0.5B indexing LLM and a 1B judge, chosen because of free/CPU constraints. The papers used far stronger models, so this is not a faithful replication of Contextual Retrieval or GraphRAG quality.
- **Judge bias/noise:** see Finding 4. RAGAS was not run (it needs a strong LLM).
- **Latency:** measured on a shared CPU box with other agents' Ollama servers active. It is not representative. Contextual and GraphRAG runs were interrupted by an Ollama HTTP 500 and resumed, so their latencies mix load conditions (the contextual p95 of 23.4 s is likely contention).
- **Simplified CRAG** (no web fallback, no trained evaluator; the rewrite branch never triggered) and **simplified GraphRAG** (spaCy NER instead of LLM extraction, Louvain instead of hierarchical Leiden, no map-reduce global search). See DECISIONS.md.
- **Single seed:** decoding is deterministic (temperature 0), so variance comes from the question sample. Bootstrap CIs are reported instead of a std across seeds.

## Phase 2: NVIDIA NIM run (IN PROGRESS: partial, measured numbers only)
Generator: `nvidia/nemotron-3-ultra-550b-a55b`. Judge: `mistralai/mistral-large-4-1t-a52b` (a different model family). The judge uses RAGAS-style prompts for faithfulness, correctness and answer relevance (Es et al. 2023), following the LLM-as-judge method of Zheng et al. 2023. This is **not** the RAGAS library. Indexes are unchanged. The small local-model tables above are the "small local model run".
The live table is in `results/nim/e2e_table.md`, regenerated by `.venv/bin/python scripts/summarize_nim.py`. State at 17:30 IST: naive, contextual and crag are generated on the original 48. naive and contextual are judged with 1 trial. Judge repeats 2 and 3, graphrag, CRAG v2 and the 83-question extension (25 multi-hop and 10 paraphrase questions, all agent-authored) are still running in `scripts/ext_chain_nim.sh`.
Original 48 (bootstrap 95% CIs):
- naive: R@5 0.979, judge correct 0.979 (0.94–1.00), faithful 1.00, answer keys present 0.917, judge–keys agreement 0.957, p95 8.8 s
- contextual: R@5 1.000, judge correct 0.979 (0.94–1.00), faithful 1.00, keys present 0.917, agreement 0.938, p95 18.2 s
- crag (v1 grader, strong model): 2/48 rewrites triggered (the small-model run had 0), 2 abstentions, keys present 0.896, p95 164.5 s
Latency depends on the NIM free tier (network, queueing, 35 rpm limiter), not on the pipelines alone.

## Qdrant vs FAISS (measured, `results/qdrant_vs_faiss.json`)
Top-10 rankings were identical on 48/48 queries, with R@5 0.979 and MRR 0.920 for both. Search latency (query embedding excluded): FAISS p50 0.0096 ms vs Qdrant local mode 0.265 ms. Size: Qdrant 0.95 MB on disk vs FAISS 0.35 MB in memory. Result: no quality difference. At 300 chunks FAISS is faster; Qdrant adds persistence and filtering.
