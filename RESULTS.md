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

> The tables above are the **small local model run** (phase 1: qwen2.5:1.5b generator, llama3.2:1b judge, n=48).

## Phase 2: NVIDIA NIM run (final, 2026-11-02)
Generator: `nvidia/nemotron-3-ultra-550b-a55b`. Judge: `mistralai/mistral-large-4-1t-a52b` (different family), one pass, temperature 0.3. The judge uses RAGAS-style prompts (Es et al. 2023) with the LLM-as-judge method of Zheng et al. 2023; this is **not the ragas library**. The indexes are the same as in phase 1. The question set has 83 questions: the original 48, plus 25 multi-hop and 10 paraphrase questions that are **agent-authored** (evidence verified verbatim). All CIs are 95% bootstrap (1,000 resamples).

### Retrieval and deterministic answer checks (all generated answers, n per subset)

**original48**

| Pipeline | n | R@5 all hops (95% CI) | MRR@10 | Answer keys present | p95 s |
| --- | --- | --- | --- | --- | --- |
| naive | 48 | 0.979 (0.94–1.00) | 0.920 | 0.917 (0.83–0.98) | 8.8 |
| contextual | 48 | 1.000 (1.00–1.00) | 0.931 | 0.917 (0.83–0.98) | 18.2 |
| crag | 48 | 0.979 (0.94–1.00) | 0.972 | 0.896 (0.81–0.98) | 164.5 |
| crag2 | 48 | 1.000 (1.00–1.00) | 1.000 | 0.875 (0.77–0.96) | 357.5 |
| graphrag | 48 | 0.958 (0.90–1.00) | 0.856 | 0.854 (0.75–0.94) | 135.3 |

**multihop**

| Pipeline | n | R@5 all hops (95% CI) | MRR@10 | Answer keys present | p95 s |
| --- | --- | --- | --- | --- | --- |
| naive | 25 | 0.560 (0.36–0.76) | 0.782 | 0.720 (0.56–0.88) | 64.1 |
| contextual | 25 | 0.600 (0.40–0.80) | 0.898 | 0.680 (0.48–0.84) | 21.8 |
| crag | 25 | 0.680 (0.48–0.84) | 0.874 | 0.760 (0.60–0.92) | 114.8 |
| crag2 | 25 | 0.680 (0.48–0.84) | 0.852 | 0.640 (0.44–0.84) | 333.2 |
| graphrag | 25 | 0.400 (0.20–0.60) | 0.730 | 0.560 (0.36–0.76) | 374.6 |

**paraphrase**

| Pipeline | n | R@5 all hops (95% CI) | MRR@10 | Answer keys present | p95 s |
| --- | --- | --- | --- | --- | --- |
| naive | 10 | 0.900 (0.70–1.00) | 0.810 | 0.900 (0.70–1.00) | 183.2 |
| contextual | 10 | 1.000 (1.00–1.00) | 0.800 | 1.000 (1.00–1.00) | 12.3 |
| crag | 10 | 0.900 (0.70–1.00) | 0.911 | 0.900 (0.70–1.00) | 1079.6 |
| crag2 | 10 | 1.000 (1.00–1.00) | 1.000 | 1.000 (1.00–1.00) | 77.5 |
| graphrag | 10 | 0.800 (0.50–1.00) | 0.700 | 0.800 (0.50–1.00) | 12.5 |

**all**

| Pipeline | n | R@5 all hops (95% CI) | MRR@10 | Answer keys present | p95 s |
| --- | --- | --- | --- | --- | --- |
| naive | 83 | 0.843 (0.76–0.92) | 0.865 | 0.855 (0.77–0.93) | 29.1 |
| contextual | 83 | 0.880 (0.81–0.95) | 0.905 | 0.855 (0.78–0.93) | 19.4 |
| crag | 83 | 0.880 (0.81–0.95) | 0.935 | 0.855 (0.78–0.93) | 234.2 |
| crag2 | 83 | 0.904 (0.84–0.96) | 0.956 | 0.819 (0.73–0.89) | 334.2 |
| graphrag | 83 | 0.771 (0.67–0.86) | 0.799 | 0.759 (0.66–0.84) | 196.4 |

(Columns: R@5 = all gold hops in top 5; answer keys present = every gold evidence key string appears in the answer. The full table, including hop-R@5, token-F1 and p50, is in `results/nim/e2e_table.md`.)

### Judge results: common judged subset (the same questions for every pipeline, one pass)
Common judged subset: N=30 (20 multi-hop, 10 paraphrase, 0 original)

| Pipeline | N | Judge correct | Judge faithful | Relevance 1–5 | Answer keys present | Judge–keys agree |
|---|---|---|---|---|---|---|
| naive | 30 | 0.800 (0.63–0.93) | 1.000 (1.00–1.00) | 4.20 | 0.800 (0.67–0.93) | 1.000 |
| contextual | 30 | 0.900 (0.80–1.00) | 1.000 (1.00–1.00) | 4.60 | 0.900 (0.77–1.00) | 1.000 |
| crag | 30 | 0.900 (0.80–1.00) | 1.000 (1.00–1.00) | 4.60 | 0.900 (0.80–1.00) | 1.000 |
| crag2 | 30 | 0.833 (0.70–0.93) | 1.000 (1.00–1.00) | 4.33 | 0.833 (0.70–0.97) | 1.000 |
| graphrag | 30 | 0.700 (0.53–0.83) | 1.000 (1.00–1.00) | 3.80 | 0.700 (0.53–0.87) | 1.000 |

**Judge N per pipeline (parsed verdicts):** naive 48 original + 22 multi-hop + 10 paraphrase; contextual 48 + 23 + 10; crag 0 + 24 + 10; crag2 0 + 23 + 10; graphrag 0 + 23 + 10. Some verdicts were missing because of empty or failed judge responses. The original-48 subset was **not judged** for crag, crag2 or graphrag; it was dropped from the judged comparison because of time (about 2 judge verdicts per minute on the free tier). On the original 48, naive and contextual both score about 0.96–0.98 judged-correct (naive 0.958 [0.90–1.00], contextual 0.979 [0.94–1.00]), which is a ceiling effect. Only one judge pass was run, so **no judge variance is reported**.

**Judge vs evidence:** on the common subset, the judge's "correct" verdict matched the deterministic answer-key check on 30/30 questions for every pipeline (agreement 1.000). On the original 48, agreement was 0.958 for naive and 0.938 for contextual: the judge accepted 2 (naive) and 3 (contextual) answers that lacked some keys, and it never rejected an answer that had all keys. The phase-1 1B judge agreed with the keys only 0.44–0.60 of the time. Faithfulness was 1.00 everywhere, which suggests the judge is lenient or the metric is saturated, so it does not separate the pipelines.

### Main findings (n=30, CIs overlap: treat as indicative, not significant)
- contextual (0.90) = crag (0.90) > crag2 (0.83) > naive (0.80) > graphrag (0.70) judged-correct on multi-hop + paraphrase. The CIs overlap heavily.
- Multi-hop is where the pipelines separate in retrieval. R@5 over all hops (n=25): crag 0.68 and crag2 0.68 vs naive 0.56, contextual 0.60, graphrag 0.40.
- GraphRAG (spaCy NER graph, not LLM-extracted) is the weakest pipeline on every subset.

### CRAG v1 vs v2 rewrite triggers (83 questions)
| | rewrites | abstentions ("weiß es nicht") | answer keys present on rewritten questions (pipeline vs naive, same questions) |
|---|---|---|---|
| crag v1 (strong generator as grader) | 11 (2 original, 7 multi-hop, 2 paraphrase) | 6 | 5/11 vs naive 4/11 |
| crag v2 (0–2 grading + sufficiency + decomposition) | 17 (8 / 8 / 1); actions: 66 correct, 1 ambiguous, 16 incorrect | 8 | 7/17 vs naive 7/17 |
| phase-1 crag (1.5B grader) | 0 | — | — |

The rewrite step is now actually exercised. **Whether it helps is a null result:** on the questions where it fired, CRAG v1 recovered 1 more answer than naive, and v2 recovered none. Overall answer keys present: v2 0.819 vs v1 0.855 vs naive 0.855. The stricter v2 grader causes more abstentions, and its p95 latency (334 s) is about 1.4× v1's (234 s).

### Latency
p95 end-to-end time: naive 29 s, contextual 19 s, crag 234 s, crag2 334 s, graphrag 196 s (all 83 questions). These times are dominated by NIM free-tier queueing, the 35 req/min limiter, retries and network delay. They are **not** a measure of the pipelines' compute cost.

## Qdrant vs FAISS (measured, `results/qdrant_vs_faiss.json`)
- Top-10 rankings were identical on 48/48 queries, with R@5 0.979 and MRR 0.920 for both.
- Search latency (query embedding excluded): FAISS p50 0.0096 ms vs Qdrant local mode 0.265 ms.
- Build time: FAISS 0.0002 s vs Qdrant 0.173 s.
- Size: Qdrant 0.95 MB on disk vs FAISS 0.35 MB in memory.
- Result: no quality difference. At 300 chunks FAISS is faster; Qdrant adds persistence and filtering.

## Limitations
- The 35 new questions are agent-authored, so they carry author bias even though the evidence was verified verbatim. p03 and p10 reuse evidence from original questions. The final set has 83 questions, not about 100.
- The judge is an LLM (one pass, single model). It is lenient on faithfulness (1.00 everywhere). The judged comparison uses only n=30, and the original-48 subset was not judged for crag, crag2 or graphrag.
- Free-tier API latency makes the timing numbers unrepresentative.
- CRAG and GraphRAG are simplified: no web search in CRAG, and NER co-occurrence in GraphRAG with summaries from the phase-1 0.5B model. The corpus is small and reduced (about 300 chunks), and contextual chunk contexts came from qwen2.5:0.5b.
- Cut for time: judge repeats 2 and 3 (so no variance), and judging crag, crag2 and graphrag on the original 48.


## Phase 3: hard eval set (v3)
Run 2026-11-03 (IST). Same corpus and indexes as phases 1–2 (229 chunks). Generator: `nvidia/nemotron-3-ultra-550b-a55b` (also the CRAG grader/rewriter). Judge: `mistralai/mistral-large-4-1t-a52b`, one pass (trial 0), temperature 0.3, seed 1000, same RAGAS-style judge prompt as phase 2 (not the ragas library); for v3 the judge's token budget was raised to 8,192 because its reasoning hit the 2,048 limit on some unanswerable questions (prompt unchanged). Free NVIDIA NIM tier.

**Question set:** `data/questions_v3.json`, 67 agent-written German questions, frozen before any v3 run (sha256 `ae7e5b3e…`, `data/questions_v3.sha256`; built by `data/build_questions_v3.py`, which asserts every evidence string is a verbatim substring of the corpus). Per type: multihop2 10, multihop3 8, comparison 10, aggregation 10, negation 9, paraphrase 10, unanswerable 10 (57 answerable).

**Coverage:** all 5 pipelines generated 67/67 answers. Parsed judge verdicts: naive 67, contextual 67, crag 67, graphrag 67, **crag2 66**. The missing crag2 verdict is `un_08` (unanswerable): the judge call failed with a connection error, and one more retry on 2026-11-03 at 16:05 IST timed out after 15 minutes without a verdict. It is **excluded** from crag2's judged numbers, not imputed. (For reference only: crag2's answer to un_08 was "Ich weiß es nicht.", which counts as an abstention in the string-match row below.)

All numbers come from `results/nim_v3/summary.md` / `summary.json`, produced by `scripts/summarize_v3.py`. Cells show mean [95% bootstrap CI, 1,000 resamples, seed 42] and n.

### Judge accuracy by question type (abstention-aware: unanswerable counts as correct only if the system abstained)
| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | 0.40 [0.10–0.70] n=10 | 0.80 [0.50–1.00] n=10 | 0.30 [0.00–0.60] n=10 | 0.30 [0.00–0.60] n=10 | 0.20 [0.00–0.50] n=10 |
| multihop3 | 0.50 [0.12–0.88] n=8 | 0.38 [0.12–0.75] n=8 | 0.38 [0.00–0.75] n=8 | 0.38 [0.00–0.75] n=8 | 0.25 [0.00–0.62] n=8 |
| comparison | 0.80 [0.60–1.00] n=10 | 0.60 [0.30–0.90] n=10 | 0.90 [0.70–1.00] n=10 | 0.70 [0.40–1.00] n=10 | 0.70 [0.40–0.90] n=10 |
| aggregation | 0.90 [0.70–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 0.60 [0.30–0.90] n=10 | 0.60 [0.30–0.90] n=10 | 0.60 [0.30–0.90] n=10 |
| negation | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 0.78 [0.44–1.00] n=9 | 0.89 [0.67–1.00] n=9 | 1.00 [1.00–1.00] n=9 |
| paraphrase | 0.90 [0.70–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 0.80 [0.50–1.00] n=10 | 0.70 [0.40–1.00] n=10 |
| unanswerable | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=10 |
| ANSWERABLE | 0.75 [0.63–0.86] n=57 | 0.81 [0.70–0.89] n=57 | 0.67 [0.54–0.79] n=57 | 0.61 [0.49–0.74] n=57 | 0.58 [0.44–0.70] n=57 |
| ALL | 0.79 [0.70–0.88] n=67 | 0.84 [0.75–0.93] n=67 | 0.72 [0.61–0.82] n=67 | 0.67 [0.55–0.77] n=66 | 0.64 [0.52–0.76] n=67 |
| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | 0.40 [0.10–0.70] n=10 | 0.70 [0.40–1.00] n=10 | 0.40 [0.10–0.70] n=10 | 0.50 [0.20–0.80] n=10 | 0.10 [0.00–0.30] n=10 |
| multihop3 | 0.12 [0.00–0.38] n=8 | 0.12 [0.00–0.38] n=8 | 0.12 [0.00–0.38] n=8 | 0.25 [0.00–0.50] n=8 | 0.12 [0.00–0.38] n=8 |
| comparison | 0.70 [0.40–0.90] n=10 | 0.60 [0.30–0.90] n=10 | 0.70 [0.40–0.90] n=10 | 0.70 [0.40–0.90] n=10 | 0.70 [0.40–0.90] n=10 |
| aggregation | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 0.70 [0.40–1.00] n=10 |
| negation | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 |
| paraphrase | 0.90 [0.70–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 0.70 [0.40–1.00] n=10 |
| unanswerable | – | – | – | – | – |
| ANSWERABLE | 0.70 [0.58–0.82] n=57 | 0.75 [0.63–0.86] n=57 | 0.72 [0.60–0.82] n=57 | 0.75 [0.65–0.86] n=57 | 0.56 [0.44–0.68] n=57 |
| ALL | 0.70 [0.58–0.82] n=57 | 0.75 [0.63–0.86] n=57 | 0.72 [0.60–0.82] n=57 | 0.75 [0.65–0.86] n=57 | 0.56 [0.44–0.68] n=57 |
| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 |
| multihop3 | 1.00 [1.00–1.00] n=8 | 1.00 [1.00–1.00] n=8 | 1.00 [1.00–1.00] n=8 | 1.00 [1.00–1.00] n=8 | 0.88 [0.62–1.00] n=8 |
| comparison | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 0.90 [0.70–1.00] n=10 | 0.90 [0.70–1.00] n=10 |
| aggregation | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 0.80 [0.50–1.00] n=10 |
| negation | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 |
| paraphrase | 0.90 [0.70–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 0.70 [0.40–1.00] n=10 |
| unanswerable | – | – | – | – | – |
| ANSWERABLE | 0.98 [0.95–1.00] n=57 | 1.00 [1.00–1.00] n=57 | 1.00 [1.00–1.00] n=57 | 0.98 [0.95–1.00] n=57 | 0.88 [0.79–0.95] n=57 |
| ALL | 0.98 [0.95–1.00] n=57 | 1.00 [1.00–1.00] n=57 | 1.00 [1.00–1.00] n=57 | 0.98 [0.95–1.00] n=57 | 0.88 [0.79–0.95] n=57 |
| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 |
| multihop3 | 1.00 [1.00–1.00] n=8 | 1.00 [1.00–1.00] n=8 | 1.00 [1.00–1.00] n=8 | 1.00 [1.00–1.00] n=8 | 1.00 [1.00–1.00] n=8 |
| comparison | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 |
| aggregation | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 |
| negation | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 |
| paraphrase | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 |
| unanswerable | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=10 |
| ANSWERABLE | 1.00 [1.00–1.00] n=57 | 1.00 [1.00–1.00] n=57 | 1.00 [1.00–1.00] n=57 | 1.00 [1.00–1.00] n=57 | 1.00 [1.00–1.00] n=57 |
| ALL | 1.00 [1.00–1.00] n=67 | 1.00 [1.00–1.00] n=67 | 1.00 [1.00–1.00] n=67 | 1.00 [1.00–1.00] n=66 | 1.00 [1.00–1.00] n=67 |
| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | 0.60 [0.30–0.90] n=10 | 0.20 [0.00–0.50] n=10 | 0.70 [0.40–1.00] n=10 | 0.70 [0.40–1.00] n=10 | 0.80 [0.50–1.00] n=10 |
| multihop3 | 0.50 [0.12–0.88] n=8 | 0.62 [0.25–0.88] n=8 | 0.62 [0.25–1.00] n=8 | 0.62 [0.25–1.00] n=8 | 0.75 [0.38–1.00] n=8 |
| comparison | 0.20 [0.00–0.40] n=10 | 0.40 [0.10–0.70] n=10 | 0.10 [0.00–0.30] n=10 | 0.30 [0.00–0.60] n=10 | 0.30 [0.10–0.60] n=10 |
| aggregation | 0.00 [0.00–0.00] n=10 | 0.00 [0.00–0.00] n=10 | 0.20 [0.00–0.50] n=10 | 0.20 [0.00–0.50] n=10 | 0.20 [0.00–0.50] n=10 |
| negation | 0.00 [0.00–0.00] n=9 | 0.00 [0.00–0.00] n=9 | 0.22 [0.00–0.56] n=9 | 0.11 [0.00–0.33] n=9 | 0.00 [0.00–0.00] n=9 |
| paraphrase | 0.10 [0.00–0.30] n=10 | 0.00 [0.00–0.00] n=10 | 0.00 [0.00–0.00] n=10 | 0.20 [0.00–0.50] n=10 | 0.30 [0.00–0.60] n=10 |
| unanswerable | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 |
| ANSWERABLE | 0.23 [0.14–0.33] n=57 | 0.19 [0.11–0.30] n=57 | 0.30 [0.19–0.42] n=57 | 0.35 [0.23–0.47] n=57 | 0.39 [0.26–0.51] n=57 |
| ALL | 0.34 [0.24–0.46] n=67 | 0.31 [0.21–0.42] n=67 | 0.40 [0.28–0.51] n=67 | 0.45 [0.33–0.57] n=67 | 0.48 [0.36–0.60] n=67 |
| pipeline | generated | judged | rewrites | CRAG fallback (no relevant) | 'weiß nicht' answers | GraphRAG global route |
|---|---|---|---|---|---|---|
| naive | 67 | 67 | 0 | 0 | 23 | 0 |
| contextual | 67 | 67 | 0 | 0 | 21 | 0 |
| crag | 67 | 67 | 20 | 15 | 27 | 0 |
| crag2 | 67 | 66 | 35 | 17 | 30 | 0 |
| graphrag | 67 | 67 | 0 | 0 | 32 | 10 |
| pipeline | acc | diff vs naive [95% CI] |
|---|---|---|
| naive | 0.788 | +0.000 [+0.000, +0.000] |
| contextual | 0.833 | +0.045 [-0.061, +0.152] |
| crag | 0.712 | -0.076 [-0.167, +0.015] |
| crag2 | 0.667 | -0.121 [-0.227, -0.030] |
| graphrag | 0.636 | -0.152 [-0.242, -0.076] |

### R@5 all-gold (every gold hop in the top 5 retrieved chunks; deterministic, answerable questions only)
| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | 0.40 [0.10–0.70] n=10 | 0.70 [0.40–1.00] n=10 | 0.40 [0.10–0.70] n=10 | 0.50 [0.20–0.80] n=10 | 0.10 [0.00–0.30] n=10 |
| multihop3 | 0.12 [0.00–0.38] n=8 | 0.12 [0.00–0.38] n=8 | 0.12 [0.00–0.38] n=8 | 0.25 [0.00–0.50] n=8 | 0.12 [0.00–0.38] n=8 |
| comparison | 0.70 [0.40–0.90] n=10 | 0.60 [0.30–0.90] n=10 | 0.70 [0.40–0.90] n=10 | 0.70 [0.40–0.90] n=10 | 0.70 [0.40–0.90] n=10 |
| aggregation | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 0.70 [0.40–1.00] n=10 |
| negation | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 |
| paraphrase | 0.90 [0.70–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 0.70 [0.40–1.00] n=10 |
| unanswerable | – | – | – | – | – |
| ANSWERABLE | 0.70 [0.58–0.82] n=57 | 0.75 [0.63–0.86] n=57 | 0.72 [0.60–0.82] n=57 | 0.75 [0.65–0.86] n=57 | 0.56 [0.44–0.68] n=57 |
| ALL | 0.70 [0.58–0.82] n=57 | 0.75 [0.63–0.86] n=57 | 0.72 [0.60–0.82] n=57 | 0.75 [0.65–0.86] n=57 | 0.56 [0.44–0.68] n=57 |
| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 |
| multihop3 | 1.00 [1.00–1.00] n=8 | 1.00 [1.00–1.00] n=8 | 1.00 [1.00–1.00] n=8 | 1.00 [1.00–1.00] n=8 | 0.88 [0.62–1.00] n=8 |
| comparison | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 0.90 [0.70–1.00] n=10 | 0.90 [0.70–1.00] n=10 |
| aggregation | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 0.80 [0.50–1.00] n=10 |
| negation | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 |
| paraphrase | 0.90 [0.70–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 0.70 [0.40–1.00] n=10 |
| unanswerable | – | – | – | – | – |
| ANSWERABLE | 0.98 [0.95–1.00] n=57 | 1.00 [1.00–1.00] n=57 | 1.00 [1.00–1.00] n=57 | 0.98 [0.95–1.00] n=57 | 0.88 [0.79–0.95] n=57 |
| ALL | 0.98 [0.95–1.00] n=57 | 1.00 [1.00–1.00] n=57 | 1.00 [1.00–1.00] n=57 | 0.98 [0.95–1.00] n=57 | 0.88 [0.79–0.95] n=57 |
| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 |
| multihop3 | 1.00 [1.00–1.00] n=8 | 1.00 [1.00–1.00] n=8 | 1.00 [1.00–1.00] n=8 | 1.00 [1.00–1.00] n=8 | 1.00 [1.00–1.00] n=8 |
| comparison | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 |
| aggregation | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 |
| negation | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=9 |
| paraphrase | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 |
| unanswerable | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=9 | 1.00 [1.00–1.00] n=10 |
| ANSWERABLE | 1.00 [1.00–1.00] n=57 | 1.00 [1.00–1.00] n=57 | 1.00 [1.00–1.00] n=57 | 1.00 [1.00–1.00] n=57 | 1.00 [1.00–1.00] n=57 |
| ALL | 1.00 [1.00–1.00] n=67 | 1.00 [1.00–1.00] n=67 | 1.00 [1.00–1.00] n=67 | 1.00 [1.00–1.00] n=66 | 1.00 [1.00–1.00] n=67 |
| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | 0.60 [0.30–0.90] n=10 | 0.20 [0.00–0.50] n=10 | 0.70 [0.40–1.00] n=10 | 0.70 [0.40–1.00] n=10 | 0.80 [0.50–1.00] n=10 |
| multihop3 | 0.50 [0.12–0.88] n=8 | 0.62 [0.25–0.88] n=8 | 0.62 [0.25–1.00] n=8 | 0.62 [0.25–1.00] n=8 | 0.75 [0.38–1.00] n=8 |
| comparison | 0.20 [0.00–0.40] n=10 | 0.40 [0.10–0.70] n=10 | 0.10 [0.00–0.30] n=10 | 0.30 [0.00–0.60] n=10 | 0.30 [0.10–0.60] n=10 |
| aggregation | 0.00 [0.00–0.00] n=10 | 0.00 [0.00–0.00] n=10 | 0.20 [0.00–0.50] n=10 | 0.20 [0.00–0.50] n=10 | 0.20 [0.00–0.50] n=10 |
| negation | 0.00 [0.00–0.00] n=9 | 0.00 [0.00–0.00] n=9 | 0.22 [0.00–0.56] n=9 | 0.11 [0.00–0.33] n=9 | 0.00 [0.00–0.00] n=9 |
| paraphrase | 0.10 [0.00–0.30] n=10 | 0.00 [0.00–0.00] n=10 | 0.00 [0.00–0.00] n=10 | 0.20 [0.00–0.50] n=10 | 0.30 [0.00–0.60] n=10 |
| unanswerable | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 |
| ANSWERABLE | 0.23 [0.14–0.33] n=57 | 0.19 [0.11–0.30] n=57 | 0.30 [0.19–0.42] n=57 | 0.35 [0.23–0.47] n=57 | 0.39 [0.26–0.51] n=57 |
| ALL | 0.34 [0.24–0.46] n=67 | 0.31 [0.21–0.42] n=67 | 0.40 [0.28–0.51] n=67 | 0.45 [0.33–0.57] n=67 | 0.48 [0.36–0.60] n=67 |
| pipeline | generated | judged | rewrites | CRAG fallback (no relevant) | 'weiß nicht' answers | GraphRAG global route |
|---|---|---|---|---|---|---|
| naive | 67 | 67 | 0 | 0 | 23 | 0 |
| contextual | 67 | 67 | 0 | 0 | 21 | 0 |
| crag | 67 | 67 | 20 | 15 | 27 | 0 |
| crag2 | 67 | 66 | 35 | 17 | 30 | 0 |
| graphrag | 67 | 67 | 0 | 0 | 32 | 10 |
| pipeline | acc | diff vs naive [95% CI] |
|---|---|---|
| naive | 0.788 | +0.000 [+0.000, +0.000] |
| contextual | 0.833 | +0.045 [-0.061, +0.152] |
| crag | 0.712 | -0.076 [-0.167, +0.015] |
| crag2 | 0.667 | -0.121 [-0.227, -0.030] |
| graphrag | 0.636 | -0.152 [-0.242, -0.076] |

### Abstention rate ("weiß es nicht"-style string match, deterministic)
| type | naive | contextual | crag | crag2 | graphrag |
|---|---|---|---|---|---|
| multihop2 | 0.60 [0.30–0.90] n=10 | 0.20 [0.00–0.50] n=10 | 0.70 [0.40–1.00] n=10 | 0.70 [0.40–1.00] n=10 | 0.80 [0.50–1.00] n=10 |
| multihop3 | 0.50 [0.12–0.88] n=8 | 0.62 [0.25–0.88] n=8 | 0.62 [0.25–1.00] n=8 | 0.62 [0.25–1.00] n=8 | 0.75 [0.38–1.00] n=8 |
| comparison | 0.20 [0.00–0.40] n=10 | 0.40 [0.10–0.70] n=10 | 0.10 [0.00–0.30] n=10 | 0.30 [0.00–0.60] n=10 | 0.30 [0.10–0.60] n=10 |
| aggregation | 0.00 [0.00–0.00] n=10 | 0.00 [0.00–0.00] n=10 | 0.20 [0.00–0.50] n=10 | 0.20 [0.00–0.50] n=10 | 0.20 [0.00–0.50] n=10 |
| negation | 0.00 [0.00–0.00] n=9 | 0.00 [0.00–0.00] n=9 | 0.22 [0.00–0.56] n=9 | 0.11 [0.00–0.33] n=9 | 0.00 [0.00–0.00] n=9 |
| paraphrase | 0.10 [0.00–0.30] n=10 | 0.00 [0.00–0.00] n=10 | 0.00 [0.00–0.00] n=10 | 0.20 [0.00–0.50] n=10 | 0.30 [0.00–0.60] n=10 |
| unanswerable | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 | 1.00 [1.00–1.00] n=10 |
| ANSWERABLE | 0.23 [0.14–0.33] n=57 | 0.19 [0.11–0.30] n=57 | 0.30 [0.19–0.42] n=57 | 0.35 [0.23–0.47] n=57 | 0.39 [0.26–0.51] n=57 |
| ALL | 0.34 [0.24–0.46] n=67 | 0.31 [0.21–0.42] n=67 | 0.40 [0.28–0.51] n=67 | 0.45 [0.33–0.57] n=67 | 0.48 [0.36–0.60] n=67 |
| pipeline | generated | judged | rewrites | CRAG fallback (no relevant) | 'weiß nicht' answers | GraphRAG global route |
|---|---|---|---|---|---|---|
| naive | 67 | 67 | 0 | 0 | 23 | 0 |
| contextual | 67 | 67 | 0 | 0 | 21 | 0 |
| crag | 67 | 67 | 20 | 15 | 27 | 0 |
| crag2 | 67 | 66 | 35 | 17 | 30 | 0 |
| graphrag | 67 | 67 | 0 | 0 | 32 | 10 |
| pipeline | acc | diff vs naive [95% CI] |
|---|---|---|
| naive | 0.788 | +0.000 [+0.000, +0.000] |
| contextual | 0.833 | +0.045 [-0.061, +0.152] |
| crag | 0.712 | -0.076 [-0.167, +0.015] |
| crag2 | 0.667 | -0.121 [-0.227, -0.030] |
| graphrag | 0.636 | -0.152 [-0.242, -0.076] |

### Paired judge accuracy vs naive (the 66 questions judged for all 5 pipelines; paired bootstrap, 1,000 resamples, seed 42)
| pipeline | acc | diff vs naive [95% CI] |
|---|---|---|
| naive | 0.788 | +0.000 [+0.000, +0.000] |
| contextual | 0.833 | +0.045 [-0.061, +0.152] |
| crag | 0.712 | -0.076 [-0.167, +0.015] |
| crag2 | 0.667 | -0.121 [-0.227, -0.030] |
| graphrag | 0.636 | -0.152 [-0.242, -0.076] |

### CRAG / GraphRAG triggers (67 questions)
| pipeline | generated | judged | rewrites | CRAG fallback (no relevant) | 'weiß nicht' answers | GraphRAG global route |
|---|---|---|---|---|---|---|
| naive | 67 | 67 | 0 | 0 | 23 | 0 |
| contextual | 67 | 67 | 0 | 0 | 21 | 0 |
| crag | 67 | 67 | 20 | 15 | 27 | 0 |
| crag2 | 67 | 66 | 35 | 17 | 30 | 0 |
| graphrag | 67 | 67 | 0 | 0 | 32 | 10 |
| pipeline | acc | diff vs naive [95% CI] |
|---|---|---|
| naive | 0.788 | +0.000 [+0.000, +0.000] |
| contextual | 0.833 | +0.045 [-0.061, +0.152] |
| crag | 0.712 | -0.076 [-0.167, +0.015] |
| crag2 | 0.667 | -0.121 [-0.227, -0.030] |
| graphrag | 0.636 | -0.152 [-0.242, -0.076] |

### Main findings (v3)
- **Naive RAG still does well.** Overall judge accuracy: contextual 0.84, naive 0.79, crag 0.72, crag2 0.67, graphrag 0.64. Contextual is +0.045 over naive (paired CI −0.061 to +0.152, not significant). crag (−0.076, CI −0.167 to +0.015) is not significantly worse than naive; crag2 (−0.121, CI −0.227 to −0.030) and graphrag (−0.152, CI −0.242 to −0.076) are significantly worse on the paired comparison.
- **Multi-hop is the hard part for every pipeline.** On multihop3, every pipeline gets 0.25–0.50 judge accuracy, and R@5 all-gold is 0.12–0.25. On multihop2, contextual is clearly best (0.80 accuracy, 0.70 R@5 all-gold vs naive 0.40 / 0.40); all n are only 8–10, so the CIs are wide.
- **CRAG's corrective loop does not convert into better answers.** crag2 has the best R@5 all-gold on answerable questions (0.75, tied with contextual), but it rewrote 35/67 questions and abstained on 0.35 of answerable questions (naive 0.23). Its extra abstentions cost more accuracy than its retrieval gains bring.
- **All pipelines abstained on all 10 unanswerable questions** (judge accuracy 1.00; crag2 n=9 judged), so the unanswerable type does not separate the pipelines.
- **GraphRAG is weakest again:** lowest R@5 all-gold on answerable questions (0.56) and the highest abstention rate on answerable questions (0.39).
- Faithfulness was 1.00 for every pipeline and type (as in phase 2), so it does not discriminate between pipelines.

### Reproduce (v3)
```bash
export NVIDIA_API_KEY=...                             # free NVIDIA NIM key (build.nvidia.com)
for p in naive contextual crag crag2 graphrag; do bash scripts/v3_pipeline_nim.sh $p; done   # generation + 1-pass judge (resumable)
bash scripts/v3_judge_only.sh <pipeline>               # re-run/resume judging only
.venv/bin/python scripts/summarize_v3.py               # -> results/nim_v3/summary.md + summary.json
```
Raw files: `results/nim_v3/e2e_<pipeline>.jsonl` (answers, ranked chunks, CRAG/GraphRAG trace) and `results/nim_v3/judge_<pipeline>.jsonl` (verdicts; failed attempts are kept with `parsed: false`).

### Limitations (v3)
- Small n per type (8–10), so most per-type CIs overlap; read per-type differences as indicative only. Only the paired overall comparison has reasonably tight CIs.
- The questions were written by the agent (an LLM) after reading the corpus, so they may carry phrasing bias even though the evidence was verified verbatim.
- One judge pass from a single judge model: no judge-variance estimate. The judge is lenient on faithfulness (1.00 everywhere). Judge accuracy was not cross-checked against answer keys for v3.
- One crag2 verdict (un_08) is missing (see above).
- CRAG has no web search, and GraphRAG uses an spaCy NER co-occurrence graph, not an LLM-extracted one. The corpus is small (229 chunks, 28 articles).
- Abstention detection is a string match on a fixed list of German phrases.
- Free-tier API: no latency claims are made for v3.
