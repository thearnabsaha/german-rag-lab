"""Contextual Retrieval (Anthropic 2024): LLM writes 1-2 sentence situating context per chunk. Deviation: only doc title + first 500 chars of doc are given (not full doc) due to 1.5B model context/CPU limits."""
import json, sys, os, time
sys.path.insert(0,"src"); from llm import generate
CTX_MODEL="qwen2.5:0.5b"  # smaller model for 229 context calls (CPU budget)
docs={d["title"]:d for d in json.load(open("data/raw/corpus.json"))}
chunks=json.load(open("data/chunks.json")); out="data/chunk_context.json"
ctx=json.load(open(out)) if os.path.exists(out) else {}
P="""<dokument titel="{t}">
{lead}
</dokument>
Hier ist ein Abschnitt aus diesem Dokument:
<abschnitt>
{c}
</abschnitt>
Gib einen kurzen Kontext (1-2 Sätze, auf Deutsch), der diesen Abschnitt im Gesamtdokument einordnet, um die Suche nach dem Abschnitt zu verbessern. Antworte nur mit dem Kontext."""
t0=time.time()
for i,c in enumerate(chunks):
    if c["id"] in ctx: continue
    ctx[c["id"]]=generate(P.format(t=c["doc"],lead=docs[c["doc"]]["text"][:500],c=c["text"]),max_tokens=48, model=CTX_MODEL)
    if i%25==0: json.dump(ctx,open(out,"w"),ensure_ascii=False); print(i,round(time.time()-t0),flush=True)
json.dump(ctx,open(out,"w"),ensure_ascii=False); print("done",len(ctx),round(time.time()-t0))
