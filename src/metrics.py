import re, numpy as np
def relevant_set(q, chunks):  # any chunk containing the verbatim evidence (overlap can duplicate it)
    return {c["id"] for c in chunks if q["evidence"] in c["text"]} | {q["gold_chunk_id"]}
def recall_at(ranked, rel, k): return float(any(i in rel for i in ranked[:k]))
def mrr_at(ranked, rel, k=10):
    for n, i in enumerate(ranked[:k]):
        if i in rel: return 1.0 / (n + 1)
    return 0.0
def ndcg_at(ranked, rel, k=10):
    dcg = sum(1/np.log2(n+2) for n, i in enumerate(ranked[:k]) if i in rel)
    idcg = sum(1/np.log2(n+2) for n in range(min(len(rel), k))); return dcg/idcg
def _toks(s): return re.findall(r"\w+", s.lower())
def token_f1(pred, ref):
    p, r = _toks(pred), _toks(ref)
    if not p or not r: return 0.0
    common = sum(min(p.count(t), r.count(t)) for t in set(p))
    if common == 0: return 0.0
    pr, rc = common/len(p), common/len(r); return 2*pr*rc/(pr+rc)
def bootstrap_ci(x, n=1000, seed=42):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
