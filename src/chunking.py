import json, re
MAX_DOC_CHARS=6000
def chunk_doc(text, size=1000, overlap=150):
    """Paragraph-aware char chunking: pack paragraphs up to `size` chars, overlap carried from previous chunk tail."""
    paras=[p.strip() for p in re.split(r"\n+", text) if p.strip() and not re.match(r"^=+.*=+$", p.strip())]
    chunks, cur = [], ""
    for p in paras:
        while len(p) > size:
            head, p = p[:size], p[size-overlap:]
            if cur: chunks.append(cur); cur=""
            chunks.append(head)
        if len(cur)+len(p)+1 > size and cur:
            chunks.append(cur); cur = cur[-overlap:].split(" ",1)[-1] + " " + p
        else: cur = (cur+"\n"+p).strip()
    if cur: chunks.append(cur)
    return chunks
def build(corpus_path="data/raw/corpus.json", out="data/chunks.json", size=1000, overlap=150):
    docs=json.load(open(corpus_path)); res=[]
    for d in docs: d["text"]=d["text"][:MAX_DOC_CHARS]  # compute budget: first 6k chars (CPU budget on a shared box) per article
    for d in docs:
        for i,c in enumerate(chunk_doc(d["text"],size,overlap)):
            res.append({"id":f"{len(res)}","doc":d["title"],"idx":i,"text":c})
    json.dump(res,open(out,"w"),ensure_ascii=False,indent=0); return docs,res
if __name__=="__main__":
    d,r=build(); print("docs",len(d),"chunks",len(r), "chars", sum(len(x["text"]) for x in r))
