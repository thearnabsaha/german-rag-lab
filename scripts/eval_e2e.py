"""End-to-end evaluation of the 4 pipelines on the same questions with the same generator; LLM-as-judge (different model family) for correctness + faithfulness.
Usage: python scripts/eval_e2e.py <pipeline> ; results appended per question to results/e2e_<pipeline>.jsonl (resumable)."""
import json, sys, os, time, re
sys.path.insert(0, "src"); import pipelines as P, metrics as M, llm
from llm import generate, JUDGE_MODEL, GEN_MODEL
name = sys.argv[1]
chunks = json.load(open("data/chunks.json")); Q = json.load(open("data/questions_v2.json" if os.environ.get("QSET") == "v2" else "data/questions.json"))
ctx = json.load(open("data/chunk_context.json")) if name == "contextual" else None
S = P.Store(chunks, ctx)
if name == "graphrag":
    import spacy; G = P.Graph(); nlp = spacy.load("de_core_news_sm")
    run = lambda q: P.graphrag(S, G, q, nlp=nlp)
else: run = {"naive": lambda q: P.naive(S, q), "contextual": lambda q: P.contextual(S, q), "crag": lambda q: P.crag(S, q), "crag2": lambda q: P.crag2(S, q)}[name]
JUDGE = """Du bist ein strenger Prüfer. Bewerte eine Antwort.
Frage: {q}
Referenzantwort: {ref}
Kontext, den das System gesehen hat:
{ctx}
Systemantwort: {a}

Gib JSON zurück: {{"correct": 1 wenn die Systemantwort inhaltlich mit der Referenzantwort übereinstimmt sonst 0, "faithful": 1 wenn jede Aussage der Systemantwort durch den Kontext gestützt ist sonst 0}}"""
def judge(q, ref, ctx_text, a):
    try:
        j = json.loads(generate(JUDGE.format(q=q, ref=ref, ctx=ctx_text[:2500], a=a), model=JUDGE_MODEL, max_tokens=30, json_mode=True))
        return int(j.get("correct", 0)) == 1, int(j.get("faithful", 0)) == 1, True
    except Exception: return False, False, False
NIM = llm.BACKEND == "nim"
if NIM: os.makedirs("results/nim", exist_ok=True)
out = f"results/nim/e2e_{name}.jsonl" if NIM else f"results/e2e_{name}.jsonl"; done = set()
if os.path.exists(out): done = {json.loads(l)["qid"] for l in open(out)}
for q in Q:
    if q["qid"] in done: continue
    t = time.perf_counter(); r = run(q["question"]); lat = time.perf_counter() - t
    rel = M.relevant_set(q, chunks) if "evidence" in q else {i for g in q["gold_chunk_ids_per_hop"] for i in g}
    ctx_text = "\n".join(S.text.get(i, "") for i in r["context_ids"])
    c, f, ok = (None, None, None) if NIM else judge(q["question"], q["reference_answer"], ctx_text, r["answer"])
    rec = dict(qid=q["qid"], pipeline=name, answer=r["answer"], ranked=r["ranked"], context_ids=r["context_ids"], trace=r["trace"], latency_s=lat,
               recall5=M.recall_at(r["ranked"], rel, 5), mrr10=M.mrr_at(r["ranked"], rel), token_f1=M.token_f1(r["answer"], q["reference_answer"]),
               evidence_in_answer=all(k.lower() in r["answer"].lower() for k in q.get("answer_keys", [q.get("evidence", "")])), judge_correct=c, judge_faithful=f, judge_parsed=ok,
               generator=GEN_MODEL, judge=None if NIM else JUDGE_MODEL)
    open(out, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(q["qid"], round(lat, 1), rec["recall5"], c, f, r["answer"][:80].replace("\n", " "), flush=True)
