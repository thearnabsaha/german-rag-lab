"""Retrieval-only evaluation (no LLM): BM25 / dense / hybrid / hybrid+rerank (+contextual variants when contexts exist) + BM25 stemming ablation."""
import json, sys, time, os, numpy as np
sys.path.insert(0, "src"); import retrieval as R, pipelines as P, metrics as M
chunks = json.load(open("data/chunks.json")); Q = json.load(open("data/questions.json"))
ctx = json.load(open("data/chunk_context.json")) if os.path.exists("data/chunk_context.json") else None
if ctx and len(ctx) < len(chunks): ctx = None
S = P.Store(chunks, ctx)
class NoStem(R.BM25):
    def __init__(s, ids, texts):
        import re; s.ids = ids; s._t = lambda t: [w for w in re.findall(r"\w+", t.lower()) if len(w) > 1]
        s.bm = R.BM25Okapi([s._t(t) for t in texts])
    def search(s, q, k=10):
        sc = s.bm.get_scores(s._t(q)); o = np.argsort(-sc)[:k]; return [(s.ids[j], float(sc[j])) for j in o]
ns = NoStem(S.ids, [S.text[i] for i in S.ids])
systems = {"bm25_nostem": lambda q: [i for i, _ in ns.search(q)], "bm25_snowball": lambda q: P.bm25_only(S, q),
           "dense_e5small": lambda q: [i for i, _ in S.dense.search(q, 10)], "hybrid_rrf": lambda q: P.hybrid_plain(S, q),
           "hybrid_rrf_rerank": lambda q: P.hybrid_plain_rerank(S, q)}
if ctx: systems.update({"contextual_hybrid_rrf": lambda q: P.contextual_hybrid_norerank(S, q),
                        "contextual_hybrid_rrf_rerank": lambda q: [i for i, _ in R.rerank(q, R.rrf([S.cdense.search(q, 50), S.cbm25.search(q, 50)], top=20), S.ctext, 10)]})
rows = []
for name, f in systems.items():
    per = []
    for q in Q:
        t = time.perf_counter(); r = f(q["question"]); lat = time.perf_counter() - t
        rel = M.relevant_set(q, chunks)
        per.append(dict(r1=M.recall_at(r, rel, 1), r5=M.recall_at(r, rel, 5), r10=M.recall_at(r, rel, 10), mrr=M.mrr_at(r, rel), ndcg=M.ndcg_at(r, rel), lat=lat))
    agg = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    agg["r5_ci"] = M.bootstrap_ci([p["r5"] for p in per]); agg["mrr_ci"] = M.bootstrap_ci([p["mrr"] for p in per])
    agg["lat_p95_ms"] = float(np.percentile([p["lat"] for p in per], 95) * 1000); agg["system"] = name; rows.append(agg)
    print(f"{name:32s} R@1 {agg['r1']:.3f} R@5 {agg['r5']:.3f} R@10 {agg['r10']:.3f} MRR@10 {agg['mrr']:.3f} nDCG@10 {agg['ndcg']:.3f} p95 {agg['lat_p95_ms']:.0f}ms", flush=True)
out = "results/retrieval_contextual.json" if ctx else "results/retrieval_baselines.json"
json.dump({"n_questions": len(Q), "n_chunks": len(chunks), "rows": rows}, open(out, "w"), indent=1); print("wrote", out)
