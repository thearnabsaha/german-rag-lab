"""Summarise NIM run: majority vote over judge trials, bootstrap 95% CIs (2000 resamples, seed 0), trial variance, judge-vs-evidence agreement."""
import json, numpy as np, os
rng = np.random.default_rng(0)
def ci(x):
    x = np.asarray(x, float); b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
S = {}; rows = []
for p in ["naive", "contextual", "crag", "graphrag"]:
    g = {r["qid"]: r for r in map(json.loads, open(f"results/nim/e2e_{p}.jsonl"))}
    J = [r for r in map(json.loads, open(f"results/nim/judge_{p}.jsonl"))] if os.path.exists(f"results/nim/judge_{p}.jsonl") else []
    by = {}
    for r in J:
        if r["parsed"]: by.setdefault(r["qid"], {})[r["trial"]] = r
    T = sorted({r["trial"] for r in J}); qs = [q for q in g if q in by]
    maj = lambda q, k: np.mean([v[k] for v in by[q].values()]) > 0.5
    corr = [maj(q, "correct") for q in qs]; faith = [maj(q, "faithful") for q in qs]
    relv = [np.mean([v["relevance"] for v in by[q].values()]) for q in qs]
    trial_means = {k: [float(np.mean([by[q][t][k] for q in qs if t in by[q]])) for t in T] for k in ["correct", "faithful", "relevance"]}
    unanim = float(np.mean([len({v["correct"] for v in by[q].values()}) == 1 for q in qs])) if qs else None
    ev = [g[q]["evidence_in_answer"] for q in qs]
    lat = [r["latency_s"] for r in g.values()]; tr = [r["trace"] for r in g.values()]
    s = dict(n_questions=len(g), n_judged=len(qs), judge_trials=len(T), judge_calls=len(J), judge_parse_fail=sum(not r["parsed"] for r in J),
             recall5=float(np.mean([r["recall5"] for r in g.values()])), mrr10=float(np.mean([r["mrr10"] for r in g.values()])),
             judge_correct=ci(corr) if qs else None, judge_faithful=ci(faith) if qs else None, relevance_1to5=ci(relv) if qs else None,
             trial_means=trial_means, trial_std={k: float(np.std(v)) for k, v in trial_means.items()}, correct_unanimous_across_trials=unanim,
             token_f1=ci([r["token_f1"] for r in g.values()]), evidence_in_answer=ci([r["evidence_in_answer"] for r in g.values()]),
             judge_evidence_agreement=float(np.mean([a == b for a, b in zip(corr, ev)])) if qs else None,
             evidence_but_judged_wrong=int(sum(e and not c for c, e in zip(corr, ev))),
             p50_s=float(np.percentile(lat, 50)), p95_s=float(np.percentile(lat, 95)),
             crag_rewrites=sum(1 for t in tr if t.get("rewrite")) if p == "crag" else None,
             crag_abstentions=sum(1 for t in tr if t.get("fallback")) if p == "crag" else None,
             crag_mean_relevant=float(np.mean([t.get("n_relevant", 0) for t in tr])) if p == "crag" else None,
             idk_answers=sum("weiß es nicht" in r["answer"].lower() for r in g.values()),
             generator=next(iter(g.values()))["generator"], judge=J[0]["judge"] if J else None)
    S[p] = s
    f = lambda c: f"{c[0]:.3f} ({c[1]:.2f}–{c[2]:.2f})" if c else "n/a"
    rows.append(f"| {p} | {s['n_questions']} | {s['recall5']:.3f} | {s['mrr10']:.3f} | {f(s['judge_correct'])} | {f(s['judge_faithful'])} | {f(s['relevance_1to5'])} | {f(s['token_f1'])} | {f(s['evidence_in_answer'])} | {s['judge_evidence_agreement'] if s['judge_evidence_agreement'] is None else round(s['judge_evidence_agreement'],3)} | {s['p50_s']:.1f} | {s['p95_s']:.1f} |")
json.dump(S, open("results/nim/summary.json", "w"), indent=1)
hdr = "| Pipeline | n | R@5 | MRR@10 | Judge correct (maj. of 3, 95% CI) | Judge faithful | Answer relevance 1–5 | Token-F1 | Evidence in answer | Judge–evidence agreement | p50 s | p95 s |\n|" + "---|" * 12
open("results/nim/e2e_table.md", "w").write(hdr + "\n" + "\n".join(rows) + "\n"); print(hdr); print("\n".join(rows))
for p, s in S.items(): print(p, "trial_std", s["trial_std"], "unanimous", s["correct_unanimous_across_trials"], "ev_but_wrong", s["evidence_but_judged_wrong"], "parsefail", s["judge_parse_fail"], "idk", s["idk_answers"], "crag", s["crag_rewrites"], s["crag_abstentions"], s["crag_mean_relevant"])
