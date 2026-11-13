"""LLM-as-judge (Zheng et al. 2023) with RAGAS-style criteria (Es et al. 2023) implemented as judge prompts (NOT the ragas library).
Usage: LLM_BACKEND=nim python scripts/judge_nim.py <pipeline> [trials=3]. Resumable: results/nim/judge_<p>.jsonl keyed by (qid, trial)."""
import json, sys, os, concurrent.futures as cf
os.environ.setdefault("NIM_MIN_TOKENS", "8192")  # judge (mistral-large-4) reasoning can exhaust 2048 tokens -> empty content (finish_reason=length)
sys.path.insert(0, "src"); import llm
if os.environ.get("JUDGE_OWNER") != "1": sys.exit("judging is driven by scripts/judge_chain_nim.sh (JUDGE_OWNER=1)")
name = sys.argv[1]; TRIALS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
chunks = {c["id"]: c["text"] for c in json.load(open("data/chunks.json"))}
V3 = os.environ.get("QSET") == "v3"; D = "results/nim_v3" if V3 else "results/nim"
Q = {q["qid"]: q for q in json.load(open("data/questions_v3.json" if V3 else "data/questions_v2.json"))}
gen = [json.loads(l) for l in open(f"{D}/e2e_{name}.jsonl")]
if os.environ.get("JUDGE_PREFIX"): gen = [g for g in gen if g["qid"].startswith(os.environ["JUDGE_PREFIX"])]  # wrap-up: judge a fixed subset only
PROMPT = """Du bist ein strenger, fairer Prüfer für ein Frage-Antwort-System. Bewerte die Systemantwort nach drei Kriterien.
Frage: {q}
Referenzantwort: {ref}
Kontext, den das System gesehen hat:
{ctx}
Systemantwort: {a}

Kriterien:
- correct: 1, wenn die Systemantwort inhaltlich mit der Referenzantwort übereinstimmt (andere Formulierung oder zusätzliche korrekte Details sind erlaubt), sonst 0.
- faithful: 1, wenn jede Aussage der Systemantwort durch den Kontext gestützt ist, sonst 0. Eine Antwort wie "Ich weiß es nicht" gilt als faithful.
- relevance: 1-5, wie direkt die Systemantwort die Frage beantwortet (5 = vollständig und direkt, 1 = beantwortet die Frage nicht).
- Unbeantwortbare Fragen: Wenn die Referenzantwort sagt, dass die Information nicht in den Dokumenten enthalten ist, ist correct=1 NUR wenn das System sich enthält (z. B. "Ich weiß es nicht"); jede konkrete Antwort ist dann correct=0. Bei beantwortbaren Fragen ist eine Enthaltung correct=0.
Gib nur JSON zurück: {{"correct": 0 oder 1, "faithful": 0 oder 1, "relevance": 1-5}}"""
out = f"{D}/judge_{name}.jsonl"
done = {(r["qid"], r["trial"]) for r in map(json.loads, open(out)) if r["parsed"]} if os.path.exists(out) else set()
jobs = [(g, t) for t in range(TRIALS) for g in gen if (g["qid"], t) not in done]
def work(gt):
    g, t = gt; q = Q[g["qid"]]
    ctx = "\n".join(chunks.get(i, "") for i in g["context_ids"])[:6000]
    rec = dict(qid=g["qid"], trial=t, pipeline=name, judge=llm.JUDGE_MODEL, seed=1000 + t, temperature=0.3, parsed=False, correct=None, faithful=None, relevance=None)
    try:
        j = json.loads(llm._nim(PROMPT.format(q=q["question"], ref=q["reference_answer"], ctx=ctx, a=g["answer"]), llm.JUDGE_MODEL, 300, True, temperature=0.3, seed=1000 + t))
        rec.update(parsed=True, correct=int(j["correct"]) == 1, faithful=int(j["faithful"]) == 1, relevance=float(j["relevance"]))
    except Exception as e: rec["error"] = str(e)[:100]
    return rec
with cf.ThreadPoolExecutor(int(os.environ.get("JUDGE_WORKERS", "24"))) as ex, open(out, "a") as f:
    for fut in cf.as_completed([ex.submit(work, j) for j in jobs]):  # write as they finish (map blocked on slow head-of-line calls)
        rec = fut.result()
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        print(rec["qid"], rec["trial"], rec["parsed"], rec["correct"], rec["faithful"], rec["relevance"], flush=True)
