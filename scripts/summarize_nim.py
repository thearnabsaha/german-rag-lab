"""Summarise the NIM run on questions_v2 by subset (original48 / multihop / paraphrase / all).
Retrieval + answer metrics recomputed from stored ranked lists and answers. Judge: majority vote over available trials.
Bootstrap 95% CI: 2000 resamples over questions, seed 0."""
import json, os, sys, numpy as np
sys.path.insert(0, "src"); import metrics as M
rng = np.random.default_rng(0)
def ci(x):
    x = np.asarray(x, float)
    if len(x) == 0: return None
    b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
Q = {q["qid"]: q for q in json.load(open("data/questions_v2.json"))}
subset = lambda q: q["subset"] if q["type"] == "single" else q["type"]
PIPES = ["naive", "contextual", "crag", "crag2", "graphrag"]
def per_q(g, q):
    hops = [set(h) for h in q["gold_chunk_ids_per_hop"]]; allg = set().union(*hops); r = g["ranked"]; a = g["answer"].lower()
    return dict(r5_all=float(all(any(i in h for i in r[:5]) for h in hops)), hop_r5=float(np.mean([any(i in h for i in r[:5]) for h in hops])),
                mrr=M.mrr_at(r, allg), f1=M.token_f1(g["answer"], q["reference_answer"]),
                keys=float(all(k.lower() in a for k in q["answer_keys"])), lat=g["latency_s"], idk=float("weiß es nicht" in a))
S = {}; tables = {}
for p in PIPES:
    fn = f"results/nim/e2e_{p}.jsonl"
    if not os.path.exists(fn): continue
    G = {}
    for r in map(json.loads, open(fn)): G[r["qid"]] = r
    J = list(map(json.loads, open(f"results/nim/judge_{p}.jsonl"))) if os.path.exists(f"results/nim/judge_{p}.jsonl") else []
    by = {}
    for r in J:
        if r["parsed"] and r["qid"] in G: by.setdefault(r["qid"], {})[r["trial"]] = r
    for sub in ["original48", "multihop", "paraphrase", "all"]:
        qs = [k for k in G if k in Q and (sub == "all" or subset(Q[k]) == sub)]
        if not qs: continue
        m = {k: per_q(G[k], Q[k]) for k in qs}; jq = [k for k in qs if k in by]
        maj = lambda k, f: float(np.mean([v[f] for v in by[k].values()]) > 0.5)
        trials = sorted({t for k in jq for t in by[k]})
        tm = {f: [float(np.mean([by[k][t][f] for k in jq if t in by[k]])) for t in trials] for f in ["correct", "faithful", "relevance"]}
        corr = [maj(k, "correct") for k in jq]; keys = [m[k]["keys"] for k in jq]
        tr = [G[k]["trace"] for k in qs]
        S[(p, sub)] = s = dict(pipeline=p, subset=sub, n=len(qs), n_judged=len(jq), trials_per_q=(min(len(by[k]) for k in jq), max(len(by[k]) for k in jq)) if jq else None,
            r5_all=ci([m[k]["r5_all"] for k in qs]), hop_r5=float(np.mean([m[k]["hop_r5"] for k in qs])), mrr=float(np.mean([m[k]["mrr"] for k in qs])),
            judge_correct=ci(corr), judge_faithful=ci([maj(k, "faithful") for k in jq]), relevance=ci([np.mean([v["relevance"] for v in by[k].values()]) for k in jq]),
            trial_means=tm, trial_std={f: float(np.std(v)) for f, v in tm.items()},
            unanimous_correct=float(np.mean([len({v["correct"] for v in by[k].values()}) == 1 for k in jq])) if jq else None,
            token_f1=ci([m[k]["f1"] for k in qs]), keys_in_answer=ci([m[k]["keys"] for k in qs]),
            judge_keys_agreement=float(np.mean([a == b for a, b in zip(corr, keys)])) if jq else None,
            keys_but_judged_wrong=int(sum(b and not a for a, b in zip(corr, keys))), judged_right_without_keys=int(sum(a and not b for a, b in zip(corr, keys))),
            p50_s=float(np.percentile([m[k]["lat"] for k in qs], 50)), p95_s=float(np.percentile([m[k]["lat"] for k in qs], 95)), idk=int(sum(m[k]["idk"] for k in qs)),
            rewrites=sum(1 for t in tr if t.get("rewrite")) if p.startswith("crag") else None, abstentions=sum(1 for t in tr if t.get("fallback")) if p.startswith("crag") else None,
            actions={a: sum(t.get("action") == a for t in tr) for a in ["correct", "ambiguous", "incorrect"]} if p == "crag2" else None,
            generator=next(iter(G.values()))["generator"], judge=J[0]["judge"] if J else None)
f = lambda c, d=3: "n/a" if not c else f"{c[0]:.{d}f} ({c[1]:.{d-1}f}–{c[2]:.{d-1}f})"
out = []
for sub in ["original48", "multihop", "paraphrase", "all"]:
    rows = [s for (p, sb), s in S.items() if sb == sub]
    if not rows: continue
    out.append(f"\n### Subset: {sub}\n\n| Pipeline | n | judged (trials) | R@5 all hops (95% CI) | hop-R@5 | MRR@10 | Judge correct (maj.) | Judge faithful | Answer relevance 1–5 | Token-F1 | Answer keys present | Judge–keys agree | p50 s | p95 s |\n|" + "---|" * 14)
    for s in rows:
        out.append(f"| {s['pipeline']} | {s['n']} | {s['n_judged']} ({s['trials_per_q']}) | {f(s['r5_all'])} | {s['hop_r5']:.3f} | {s['mrr']:.3f} | {f(s['judge_correct'])} | {f(s['judge_faithful'])} | {f(s['relevance'],2)} | {f(s['token_f1'])} | {f(s['keys_in_answer'])} | {'n/a' if s['judge_keys_agreement'] is None else round(s['judge_keys_agreement'],3)} | {s['p50_s']:.1f} | {s['p95_s']:.1f} |")
open("results/nim/e2e_table.md", "w").write("\n".join(out) + "\n")
json.dump({f"{p}|{sb}": s for (p, sb), s in S.items()}, open("results/nim/summary.json", "w"), indent=1)
print("\n".join(out))
for (p, sb), s in S.items():
    print(p, sb, "trial_std", {k: round(v, 3) for k, v in s["trial_std"].items()}, "unanim", s["unanimous_correct"], "keys_but_wrong", s["keys_but_judged_wrong"], "right_wo_keys", s["judged_right_without_keys"], "idk", s["idk"], "rew", s["rewrites"], "abst", s["abstentions"], s["actions"])
