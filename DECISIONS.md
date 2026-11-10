# DECISIONS

Every important choice, why, alternatives, trade-off. Constraints throughout: free/local only, a **shared, CPU-only box** (8 vCPU, 16 GB RAM, no GPU; other agents' LLM servers were running concurrently, load average 17–25), no paid API keys (`GROQ_API_KEY`/`GEMINI_API_KEY` were not set).

## Corpus
- **Chose:** 28 German Wikipedia articles on immigration/admin/tax topics (Blaue Karte EU, Niederlassungserlaubnis, Aufenthaltsgesetz, Einbürgerung, Steuer-ID, Einkommen-/Lohn-/Umsatz-/Kirchensteuer, Soli, Kindergeld, BAMF, Ausländerbehörde, ...) via the MediaWiki API (plain-text extracts, revision ids saved in `data/raw/corpus.json`).
- **Tried and rejected:** official government pages (make-it-in-germany.com). All 6 requests returned a bot-protection page ("Radware Page", 43 chars of text), so no usable text. BAMF URL returned 404. Six Wikipedia titles did not resolve (e.g. "Chancenkarte", "Steuerklasse (Deutschland)"); they were skipped, not substituted by hand.
- **Truncation:** each article is cut to its first 6,000 characters. A first attempt used 12,000 chars (395 chunks), but LLM context generation ran at 0.3–2 tokens/s under box contention (≈2.5 min/chunk), so it was infeasible. Trade-off: smaller, easier corpus (229 chunks), so absolute retrieval scores are optimistic compared with a full-article index.

## Chunking
- Paragraph-aware packing to ≤1,000 chars with 150-char overlap (`src/chunking.py`). Wikipedia section headings are dropped. Alternatives: fixed token windows, semantic chunking. Kept simple and deterministic; there was no CPU budget for a chunk-size ablation with the LLM pipelines.

## Question set
- 48 German questions written by the agent (an LLM) from the downloaded chunk text. Each has a reference answer, a gold chunk id, and a **verbatim evidence substring**. A script asserts that the evidence occurs in the gold chunk; all 48 pass. They cover 24 of the 28 docs.
- Relevance for metrics = any chunk containing the evidence string. Overlap can duplicate evidence into a neighbouring chunk, and that chunk is not penalised.
- Bias: the questions are mostly factoid and lexically close to the source sentence, which favours BM25. Single author, no human annotation.

## Embeddings / vector store
- `intfloat/multilingual-e5-small` (Wang et al. 2022/2024, "Multilingual E5"), with the required `query:`/`passage:` prefixes. Chosen for CPU speed and German support. Alternatives: e5-base and BAAI/bge-m3 (Chen et al. 2024). Rejected because of RAM/CPU on the shared box.
- Vector store: **FAISS IndexFlatIP** (exact cosine). pgvector/Chroma were not needed at 229 vectors, and FAISS needs no server.

## Lexical retrieval
- BM25Okapi (rank_bm25) with the NLTK Snowball German stemmer. Ablation: no stemming. No compound splitting (not implemented).

## Fusion / reranker
- Reciprocal Rank Fusion, k=60 (Cormack et al. 2009), top 50 from each retriever.
- Reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (multilingual MiniLM trained on mMARCO, Bonifacio et al. 2021). Alternative: bge-reranker-base/v2-m3, which is larger and slower on CPU.

## LLMs (all local via Ollama, CPU, temperature 0, seed 42)
- **Generator:** `qwen2.5:1.5b` (Q4 GGUF from the Ollama library), the same for all 4 pipelines and also used for CRAG grading and query rewriting.
- **Indexing-time LLM** (contextual chunk context, GraphRAG community summaries): `qwen2.5:0.5b`, a smaller model forced by CPU budget. This weakens Contextual Retrieval and GraphRAG compared with the papers, which used Claude/GPT-4-class models.
- **Judge:** `llama3.2:1b`, a different model family from the generator to reduce self-preference bias (Zheng et al. 2023, "Judging LLM-as-a-judge"). Caveat: a 1B judge is weak and noisy. We therefore also report deterministic metrics (token-F1 against the reference, evidence-string-in-answer).
- **RAGAS (Es et al. 2023)** was not used. Its metrics need a strong instruction-following LLM (OpenAI by default), and a 1B local model would make the decomposition-based faithfulness unreliable. Instead we use a RAGAS-inspired binary judge for faithfulness and correctness.
- Ollama ran as a separate server on port 11435 with `num_gpu=0` (forced CPU), because the default server reported a phantom partial GPU offload and was shared with other agents' models.

## Pipelines
- (a) **Naive RAG:** dense top-5 → generator.
- (b) **Contextual Retrieval** (Anthropic, Sep 2024): LLM-written 1–2 sentence context is prepended to every chunk before both BM25 and dense indexing → RRF → cross-encoder rerank → top-5. Deviation: the LLM sees only the title plus the first 500 chars of the article, not the whole document (context/CPU limits), and it uses a 0.5B model.
- (c) **Corrective RAG** (CRAG, Yan et al. 2024; Self-RAG reflection idea, Asai et al. 2023): dense top-5 → LLM grades which chunks are relevant (JSON). If none are relevant, the LLM rewrites the query → hybrid (dense+BM25 on the rewrite, plus BM25 on the original) → re-grade. If still none, it abstains ("Ich weiß es nicht"). Differences from the paper: no trained T5 evaluator (an LLM prompt instead), no web-search fallback, and no knowledge-strip decomposition.
- (d) **GraphRAG-style** (Edge et al. 2024): entities come from spaCy `de_core_news_sm` NER (ORG/LOC/PER/MISC) plus the doc title, **not LLM extraction**. Edges are within-chunk co-occurrence. Communities are found with Louvain (networkx, seed 42; the paper uses hierarchical Leiden). LLM summaries are written only for the 15 largest communities. Query time: local search ranks chunks by the number of query entities they mention (string match + NER), with dense score as the tie-break and fallback; the summary of the best-matching community is prepended as global context. There is no map-reduce global search and no relationship descriptions. This is a much-simplified approximation.

## Metrics
- Retrieval: Recall@1/5/10, MRR@10, nDCG@10 against evidence-bearing chunks, with 95% bootstrap CIs (1,000 resamples, seed 42) on R@5 and MRR.
- E2E: judge correctness and faithfulness (binary), token-F1, evidence-in-answer, and p95 end-to-end latency (retrieval + all LLM calls). Latency is dominated by shared-CPU contention and is **not** representative of a dedicated machine.

## Post-run notes (final)
- **Ollama HTTP 500s** interrupted the contextual (at q35) and GraphRAG runs. `src/llm.py` now retries up to 4 times with backoff, and `eval_e2e.py` resumes from the jsonl. All 4 pipelines completed 48/48.
- **Judge weakness, confirmed quantitatively:** in 18–25 of 48 answers per pipeline the answer contains the exact gold evidence, yet llama3.2:1b marked it incorrect (for example "1920" and "Lohnsteuerkarte"). Judge/evidence agreement was 0.44–0.60. *Decision:* report the judge score, but treat deterministic evidence-in-answer and token-F1 as primary. *Alternative:* a stronger free judge (Groq/Gemini free tier). No key was available.
- **CRAG rewrite never fired:** the 1.5B grader marked ≥1 chunk relevant for every question (4.23/5 on average). It is a permissive grader, so CRAG ≈ naive with filtering. Calibrating the grader is noted as future work.
- **No pipeline beat the naive baseline end to end.** This is reported as is.

## Phase 2: NVIDIA NIM re-run (2026-11-02)
- **Generator:** `nvidia/nemotron-3-ultra-550b-a55b` via the NIM free tier (OpenAI-compatible endpoint). It was chosen because it was the fastest strong model in test calls (about 1.7 s). It is used for all five pipelines, including CRAG grading and rewriting.
- **Judge:** `mistralai/mistral-large-4-1t-a52b`. It comes from a different model family than the generator and is larger, to reduce self-preference bias (Zheng et al. 2023). Settings: temperature 0.3, seed 1000+trial. It scores correctness, faithfulness and answer relevance (1–5) with RAGAS-style German prompts (Es et al. 2023); **this is not the ragas library.**
- These models were unavailable on NIM (404/410) and could not be used: llama-3.1-405b, qwen3-235b, deepseek-v3.1, mistral-large-2, gpt-oss-120b.
- **Rate limiting:** a sliding-window limiter at 35 requests/min per process, plus 7 retries with exponential backoff. All runs are resumable from jsonl files. The API key is read only from `os.environ`, and request headers are never logged.
- **Indexes are unchanged** from phase 1. The phase-1 indexing-time LLM (qwen2.5:0.5b contexts, GraphRAG summaries) is therefore still a limitation.
- **Question set v2 (83 questions):** the original 48, plus 25 multi-hop questions (each needs at least 2 documents; gold chunks are listed per hop), plus 10 low-overlap paraphrase questions. The 35 new questions are agent-authored, and every evidence string was verified verbatim against the chunks. p03 and p10 paraphrase original questions. I stopped at 83 instead of about 100 because NIM throughput was too low (CRAG calls took up to several minutes each).
- **CRAG v2 (`crag2`):** each retrieved chunk is graded 0/1/2 (only 2 counts as relevant), plus a "sufficient" flag. If the context is insufficient, the question is split into up to 2 sub-queries, retrieved again with BM25+dense RRF, and re-graded. The pipeline abstains if no chunk scores 2. This was built because v1's rewrite never fired with the 1.5B grader.
- **Judging cut (time box):** one judge pass only. naive and contextual were judged on all 83 questions; crag, crag2 and graphrag only on multi-hop + paraphrase. Comparisons use the common subset of 30 questions with parsed verdicts for all five pipelines (`scripts/common_subset.py`). There were no judge repeats, so no variance is reported.
- **Vector store:** I compared Qdrant (local mode) with FAISS; see RESULTS. FAISS stays the default.

## Phase 3 – hard question set v3 (fixed before any v3 run)
- `data/questions_v3.json` (67 agent-written questions: multihop2 10, multihop3 8, comparison 10, aggregation 10, negation 9, paraphrase 10, unanswerable 10). Built by `data/build_questions_v3.py`, which asserts every evidence string is a verbatim substring of `data/chunks.json`; gold ids per hop = **all** chunks containing that string. Frozen with `data/questions_v3.sha256` and committed before the first run; no edits or drops after that. v1/v2 untouched. Caveat: the agent wrote the questions after reading the corpus, so there may be phrasing bias; paraphrase items deliberately avoid the source wording.
- Unanswerable controls: each was checked by grep so the answer is not in the corpus. Scoring: correct = the system abstains (says the information is not in the documents); any concrete answer = incorrect. These items are excluded from R@5.
- R@5 reported two ways: all-gold (every hop has ≥1 gold chunk in the top 5) and any-gold (≥1 gold chunk in the top 5).
- GraphRAG routing rule (fixed in advance): `type == "aggregation"` → global route (map over Louvain community summaries, then reduce); all other types → the existing local entity route. This uses the gold type label, so it is an oracle router, and that is stated as a limitation. Simplifications compared with Edge et al. 2024: one level of Louvain communities rather than a hierarchical Leiden; summaries generated once with the same generator; no helpfulness scoring/ranking of map answers beyond top-3 communities chosen by embedding similarity of summary to query, each map step sees its summary + 2 best member chunks; reduce = one generator call; spaCy NER rather than LLM extraction of entities and relations.
