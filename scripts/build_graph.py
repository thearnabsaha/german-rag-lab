"""GraphRAG-style index (simplified Edge et al. 2024): spaCy de_core_news_sm NER (not LLM extraction) -> entity co-occurrence graph
(edge = entities co-occurring in a chunk) -> Louvain communities (networkx, seed 42) -> LLM summary per community (largest N only)."""
import json, sys, collections, networkx as nx, spacy, time
sys.path.insert(0, "src"); from llm import generate
INDEX_MODEL = "qwen2.5:0.5b"  # same indexing-time LLM as contextualization
N_SUMMARIES = int(sys.argv[1]) if len(sys.argv) > 1 else 30
nlp = spacy.load("de_core_news_sm"); chunks = json.load(open("data/chunks.json"))
ent2chunks = collections.defaultdict(set); G = nx.Graph()
for c in chunks:
    ents = {e.text.strip().lower() for e in nlp(c["text"]).ents if e.label_ in ("ORG","LOC","PER","MISC") and len(e.text.strip()) > 2}
    ents.add(c["doc"].lower())  # document title as entity
    for e in ents: ent2chunks[e].add(c["id"]); G.add_node(e)
    el = sorted(ents)
    for i in range(len(el)):
        for j in range(i+1, len(el)):
            w = G.get_edge_data(el[i], el[j], {}).get("weight", 0); G.add_edge(el[i], el[j], weight=w+1)
comms = nx.community.louvain_communities(G, weight="weight", seed=42)
comms = sorted(comms, key=len, reverse=True)
out = []; t0 = time.time()
for n, cm in enumerate(comms):
    ents = sorted(cm, key=lambda e: -G.degree(e, weight="weight"))
    rec = {"id": n, "entities": list(cm)}
    if n < N_SUMMARIES and len(cm) >= 3:
        cids = collections.Counter(c for e in ents[:15] for c in ent2chunks[e]).most_common(3)
        txt = "\n".join(next(x["text"][:600] for x in chunks if x["id"] == cid) for cid, _ in cids)
        rec["summary"] = generate(f"Fasse in 2-3 Sätzen auf Deutsch zusammen, worum es bei diesen zusammenhängenden Begriffen geht: {', '.join(ents[:15])}\n\nBelegtexte:\n{txt}\n\nZusammenfassung:", max_tokens=90, model=INDEX_MODEL)
        print(n, len(cm), round(time.time()-t0), flush=True)
    out.append(rec)
json.dump({"ent2chunks": {e: sorted(v) for e, v in ent2chunks.items()}, "communities": out,
           "stats": {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "communities": len(comms), "summaries": sum("summary" in c for c in out)}},
          open("data/graph.json", "w"), ensure_ascii=False)
print("stats", G.number_of_nodes(), G.number_of_edges(), len(comms))
