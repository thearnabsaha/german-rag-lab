"""Four RAG pipelines. Each returns dict(ranked=[chunk ids, best first, up to 10], context_ids=[ids given to generator], answer, trace)."""
import json, re, time
import networkx as nx, numpy as np
from llm import generate
import retrieval as R

GEN_PROMPT = """Beantworte die Frage ausschließlich anhand der folgenden Textauszüge. Antworte kurz (ein Satz). Wenn die Antwort nicht in den Auszügen steht, antworte "Ich weiß es nicht."

{ctx}

Frage: {q}
Antwort:"""
def answer(q, ids, texts):
    if not ids: return "Ich weiß es nicht."
    ctx = "\n\n".join(f"[{n+1}] {texts[i][:1000]}" for n, i in enumerate(ids))
    return generate(GEN_PROMPT.format(ctx=ctx, q=q), max_tokens=64)

class Store:
    def __init__(self, chunks, contexts=None):
        self.ids = [c["id"] for c in chunks]; self.text = {c["id"]: c["text"] for c in chunks}
        self.doc = {c["id"]: c["doc"] for c in chunks}
        self.dense = R.Dense(self.ids, [self.text[i] for i in self.ids])
        self.bm25 = R.BM25(self.ids, [self.text[i] for i in self.ids])
        if contexts:  # Contextual Retrieval indexes: context + chunk (Anthropic 2024)
            ct = [contexts[i] + "\n" + self.text[i] for i in self.ids]
            self.ctext = dict(zip(self.ids, ct))
            self.cdense = R.Dense(self.ids, ct); self.cbm25 = R.BM25(self.ids, ct)

# (a) naive dense RAG
def naive(S, q, k=5):
    r = S.dense.search(q, 10); ids = [i for i, _ in r]
    return dict(ranked=ids, context_ids=ids[:k], answer=answer(q, ids[:k], S.text), trace={})

# retrieval-only baselines/ablations (no LLM)
def bm25_only(S, q): return [i for i, _ in S.bm25.search(q, 10)]
def hybrid_plain(S, q): return [i for i, _ in R.rrf([S.dense.search(q, 50), S.bm25.search(q, 50)], top=10)]
def hybrid_plain_rerank(S, q):
    return [i for i, _ in R.rerank(q, R.rrf([S.dense.search(q, 50), S.bm25.search(q, 50)], top=20), S.text, 10)]
def contextual_hybrid_norerank(S, q): return [i for i, _ in R.rrf([S.cdense.search(q, 50), S.cbm25.search(q, 50)], top=10)]

# (b) Contextual Retrieval: contextualized BM25 + dense, RRF, cross-encoder rerank
def contextual(S, q, k=5):
    cand = R.rrf([S.cdense.search(q, 50), S.cbm25.search(q, 50)], top=20)
    ids = [i for i, _ in R.rerank(q, cand, S.ctext, 10)]
    return dict(ranked=ids, context_ids=ids[:k], answer=answer(q, ids[:k], S.text), trace={})

# (c) Corrective RAG (CRAG-style grading + query rewrite + fallback)
GRADE = """Frage: {q}

{ctx}

Welche der nummerierten Auszüge enthalten Informationen, die die Frage beantworten? Antworte als JSON: {{"relevant": [Nummern]}}. Wenn keiner relevant ist: {{"relevant": []}}"""
REWRITE = """Formuliere die folgende Suchanfrage für eine Suche in deutschen Behörden-/Lexikontexten um. Nutze Schlüsselbegriffe und Synonyme. Gib nur die neue Suchanfrage aus.
Anfrage: {q}
Neue Anfrage:"""
def grade(q, ids, texts):
    ctx = "\n\n".join(f"[{n+1}] {texts[i][:700]}" for n, i in enumerate(ids))
    try:
        rel = json.loads(generate(GRADE.format(q=q, ctx=ctx), max_tokens=40, json_mode=True)).get("relevant", [])
        rel = [int(x) for x in rel if str(x).isdigit() and 1 <= int(x) <= len(ids)]
    except Exception: rel = []
    return [ids[n-1] for n in dict.fromkeys(rel)]
def crag(S, q, k=5):
    r = [i for i, _ in S.dense.search(q, 10)]; tr = {"rewrite": None, "fallback": False}
    rel = grade(q, r[:k], S.text)
    if not rel:
        nq = generate(REWRITE.format(q=q), max_tokens=40).split("\n")[0]; tr["rewrite"] = nq
        r = [i for i, _ in R.rrf([S.dense.search(nq, 50), S.bm25.search(nq, 50), S.bm25.search(q, 50)], top=10)]
        rel = grade(q, r[:k], S.text)
        if not rel: tr["fallback"] = True
    tr["n_relevant"] = len(rel)
    ranked = rel + [i for i in r if i not in rel]
    return dict(ranked=ranked[:10], context_ids=rel, answer=answer(q, rel, S.text), trace=tr)

# (d) GraphRAG-style (simplified)
class Graph:
    def __init__(self, path="data/graph.json"):
        g = json.load(open(path)); self.ent2chunks = g["ent2chunks"]; self.comms = g["communities"]
        self.ent_comm = {e: c["id"] for c in self.comms for e in c["entities"]}
        self.csum = {c["id"]: c.get("summary", "") for c in self.comms}
        sums = [c for c in self.comms if c.get("summary")]
        self.sum_ids = [c["id"] for c in sums]
        self.sum_vec = R.embed([c["summary"] for c in sums], "passage") if sums else None
def graphrag(S, G, q, k=5, nlp=None):
    ql = q.lower(); qv = R.embed([q], "query")
    ents = [e for e in G.ent2chunks if len(e) > 3 and re.search(r"\b" + re.escape(e) + r"\b", ql)]
    if nlp: ents += [e.text.lower() for e in nlp(q).ents if e.text.lower() in G.ent2chunks]
    ents = list(dict.fromkeys(ents))
    dense = dict(S.dense.search(q, len(S.ids), qv=qv))
    score = {}
    for e in ents:
        for c in G.ent2chunks[e]: score[c] = score.get(c, 0) + 1
    ranked = sorted(score, key=lambda c: (-score[c], -dense.get(c, 0)))
    ranked += [c for c, _ in sorted(dense.items(), key=lambda x: -x[1]) if c not in score]
    ranked = ranked[:10]
    summ = ""
    if G.sum_vec is not None:  # community summary context (global signal)
        comm_hits = [G.ent_comm[e] for e in ents if e in G.ent_comm]
        cid = max(set(comm_hits), key=comm_hits.count) if comm_hits else G.sum_ids[int(np.argmax(G.sum_vec @ qv[0]))]
        summ = G.csum.get(cid, "")
    texts = dict(S.text); ctx_ids = ranked[:k]
    if summ: texts["__comm"] = "Community-Zusammenfassung: " + summ; ctx_ids = ["__comm"] + ctx_ids
    return dict(ranked=ranked, context_ids=ranked[:k], answer=answer(q, ctx_ids, texts), trace={"entities": ents, "community_summary": bool(summ)})
