"""FAISS IndexFlatIP vs Qdrant local mode (qdrant-client, path=) on identical e5-small vectors, 229 chunks, 48 questions."""
import json, sys, time, shutil, os, numpy as np, faiss, tracemalloc
sys.path.insert(0, "src"); import retrieval as R, metrics as M
from qdrant_client import QdrantClient, models as qm
chunks = json.load(open("data/chunks.json")); Q = json.load(open("data/questions.json"))
ids = [c["id"] for c in chunks]; V = R.embed([c["text"] for c in chunks], "passage").astype("float32")
QV = [R.embed([q["question"]], "query").astype("float32") for q in Q]  # query embedding excluded from timed search
res = {}
t = time.perf_counter(); fi = faiss.IndexFlatIP(V.shape[1]); fi.add(V); res["faiss_build_s"] = time.perf_counter() - t
path = "/tmp/qdrant_rag"; shutil.rmtree(path, ignore_errors=True)
t = time.perf_counter(); qc = QdrantClient(path=path)
qc.create_collection("c", vectors_config=qm.VectorParams(size=V.shape[1], distance=qm.Distance.DOT))
qc.upsert("c", points=[qm.PointStruct(id=i, vector=V[i].tolist()) for i in range(len(ids))]); res["qdrant_build_s"] = time.perf_counter() - t
def run(fn):
    lat, r5, mrr, rk = [], [], [], []
    for q, qv in zip(Q, QV):
        t = time.perf_counter(); r = fn(qv); lat.append((time.perf_counter() - t) * 1000)
        rel = M.relevant_set(q, chunks); r5.append(M.recall_at(r, rel, 5)); mrr.append(M.mrr_at(r, rel)); rk.append(r)
    return dict(recall5=float(np.mean(r5)), mrr10=float(np.mean(mrr)), p50_ms=float(np.percentile(lat, 50)), p95_ms=float(np.percentile(lat, 95))), rk
ff = lambda qv: [ids[j] for j in fi.search(qv, 10)[1][0]]
qf = lambda qv: [ids[p.id] for p in qc.query_points("c", query=qv[0].tolist(), limit=10).points]
for f in (ff, qf): [f(qv) for qv in QV[:5]]  # warm-up
res["faiss"], a = run(ff); res["qdrant"], b = run(qf)
res["identical_top10_rankings"] = sum(x == y for x, y in zip(a, b)); res["n_queries"] = len(Q)
res["qdrant_disk_bytes"] = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
res["faiss_index_bytes"] = int(fi.ntotal * fi.d * 4)
json.dump(res, open("results/qdrant_vs_faiss.json", "w"), indent=1); print(json.dumps(res, indent=1))
