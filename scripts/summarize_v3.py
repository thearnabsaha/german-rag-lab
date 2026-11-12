"""Phase 3 summary on the frozen hard set v3: per-type R@5 (all-gold / any-gold), judge accuracy (abstention-aware), faithfulness,
N and bootstrap 95% CIs (1000 resamples, seed 42), CRAG trigger counts. Writes results/nim_v3/summary.md + summary.json."""
import json, os, sys, numpy as np
sys.path.insert(0, "src"); from metrics import bootstrap_ci
Q = {q["qid"]: q for q in json.load(open("data/questions_v3.json"))}
P = ["naive", "contextual", "crag", "crag2", "graphrag"]; TYPES = ["multihop2", "multihop3", "comparison", "aggregation", "negation", "paraphrase", "unanswerable"]
ABST = ("ich weiß es nicht", "nicht in den", "nicht enthalten", "keine information", "keine angabe")
def load(f): return [json.loads(l) for l in open(f)] if os.path.exists(f) else []
def fmt(x):
    if not x: return "–"
    m, lo, hi = np.mean(x), *bootstrap_ci(x); return f"{m:.2f} [{lo:.2f}–{hi:.2f}] n={len(x)}"
S, out = {}, ["# Phase 3 – hard set v3 (67 q, sha256 ae7e5b3e…)\n"]
for p in P:
    E = {r["qid"]: r for r in load(f"results/nim_v3/e2e_{p}.jsonl")}
    J = {r["qid"]: r for r in load(f"results/nim_v3/judge_{p}.jsonl") if r.get("parsed") and r["trial"] == 0}
    rows = {}
    for t in TYPES + ["ALL", "ANSWERABLE"]:
        qs = [q for q in E if (t == "ALL" or (t == "ANSWERABLE" and Q[q]["answerable"]) or Q[q]["type"] == t)]
        ans = [q for q in qs if Q[q]["answerable"]]
        allg = [float(all(any(i in E[q]["ranked"][:5] for i in h) for h in Q[q]["gold_chunk_ids_per_hop"])) for q in ans]
        anyg = [float(any(i in E[q]["ranked"][:5] for i in Q[q]["gold_chunk_ids"])) for q in ans]
        acc = [float(J[q]["correct"]) for q in qs if q in J]; fa = [float(J[q]["faithful"]) for q in qs if q in J]
        absr = [float(any(a in E[q]["answer"].lower() for a in ABST)) for q in qs]
        rows[t] = dict(n_gen=len(qs), r5_all=allg, r5_any=anyg, acc=acc, faith=fa, abstain=absr)
    tr = [E[q]["trace"] for q in E]
    trig = dict(rewrites=sum(bool(t.get("rewrite")) for t in tr), fallback_or_abstain=sum(bool(t.get("fallback")) for t in tr),
                abstain_answers=sum(any(a in E[q]["answer"].lower() for a in ABST) for q in E),
                global_route=sum(t.get("route") == "global" for t in tr))
    S[p] = dict(rows=rows, triggers=trig, n_gen=len(E), n_judged=len(J))
for metric, title in [("acc", "Judge accuracy (abstention-aware; unanswerable correct = abstained)"), ("r5_all", "R@5 all-gold (every hop retrieved)"),
                      ("r5_any", "R@5 any-gold"), ("faith", "Faithfulness"), ("abstain", "Abstention rate (string match)")]:
    out += [f"\n## {title}\n", "| type | " + " | ".join(P) + " |", "|---" * (len(P) + 1) + "|"]
    for t in TYPES + ["ANSWERABLE", "ALL"]:
        out.append(f"| {t} | " + " | ".join(fmt(S[p]["rows"][t][metric]) for p in P) + " |")
out += ["\n## Triggers / coverage\n", "| pipeline | generated | judged | rewrites | CRAG fallback (no relevant) | 'weiß nicht' answers | GraphRAG global route |", "|---|---|---|---|---|---|---|"]
for p in P:
    t = S[p]["triggers"]; out.append(f"| {p} | {S[p]['n_gen']} | {S[p]['n_judged']} | {t['rewrites']} | {t['fallback_or_abstain']} | {t['abstain_answers']} | {t['global_route']} |")
# paired naive vs others on commonly judged questions
J = {p: {r["qid"]: r for r in load(f"results/nim_v3/judge_{p}.jsonl") if r.get("parsed") and r["trial"] == 0} for p in P}
common = sorted(set.intersection(*[set(J[p]) for p in P]))
out += [f"\n## Paired comparison vs naive on questions judged for all 5 pipelines (N={len(common)})\n", "| pipeline | acc | diff vs naive [95% CI] |", "|---|---|---|"]
rng = np.random.default_rng(42)
for p in P:
    a = np.array([J[p][q]["correct"] for q in common], float); n = np.array([J["naive"][q]["correct"] for q in common], float)
    if not len(common): break
    d = a - n; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
    out.append(f"| {p} | {a.mean():.3f} | {d.mean():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}] |")
open("results/nim_v3/summary.md", "w").write("\n".join(out) + "\n")
json.dump({p: dict(triggers=S[p]["triggers"], n_gen=S[p]["n_gen"], n_judged=S[p]["n_judged"],
                   rows={t: {k: (float(np.mean(v)) if v else None) for k, v in r.items() if k != "n_gen"} | {"n": r["n_gen"]} for t, r in S[p]["rows"].items()}) for p in P},
          open("results/nim_v3/summary.json", "w"), indent=1)
print("\n".join(out))
