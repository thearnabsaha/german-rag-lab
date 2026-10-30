import json, re, numpy as np, faiss
from rank_bm25 import BM25Okapi
from nltk.stem.snowball import GermanStemmer
_st = GermanStemmer()
EMB_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
def tok(t):
    return [_st.stem(w) for w in re.findall(r"\w+", t.lower()) if len(w) > 1]
_emb = None
def embedder():
    global _emb
    if _emb is None:
        from sentence_transformers import SentenceTransformer
        _emb = SentenceTransformer(EMB_MODEL, device="cpu")
    return _emb
def embed(texts, kind):  # e5 requires query:/passage: prefixes
    return embedder().encode([f"{kind}: {t}" for t in texts], batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype("float32")
class Dense:
    def __init__(self, ids, texts):
        self.ids = ids; v = embed(texts, "passage")
        self.index = faiss.IndexFlatIP(v.shape[1]); self.index.add(v)
    def search(self, q, k=10, qv=None):
        qv = embed([q], "query") if qv is None else qv
        s, i = self.index.search(qv, k); return [(self.ids[j], float(x)) for j, x in zip(i[0], s[0])]
class BM25:
    def __init__(self, ids, texts):
        self.ids = ids; self.bm = BM25Okapi([tok(t) for t in texts])
    def search(self, q, k=10):
        s = self.bm.get_scores(tok(q)); o = np.argsort(-s)[:k]; return [(self.ids[j], float(s[j])) for j in o]
def rrf(lists, k=60, top=20):
    sc = {}
    for l in lists:
        for r, (i, _) in enumerate(l): sc[i] = sc.get(i, 0) + 1 / (k + r + 1)
    return sorted(sc.items(), key=lambda x: -x[1])[:top]
_rr = None
def rerank(q, cands, texts, top=10):
    global _rr
    if _rr is None:
        from sentence_transformers import CrossEncoder
        _rr = CrossEncoder(RERANK_MODEL, device="cpu", max_length=512)
    s = _rr.predict([(q, texts[i]) for i, _ in cands], show_progress_bar=False)
    return sorted([(i, float(x)) for (i, _), x in zip(cands, s)], key=lambda x: -x[1])[:top]
