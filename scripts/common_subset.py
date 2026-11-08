"""Judge metrics on the COMMON judged subset: questions with a parsed verdict for all five pipelines (one judge pass)."""
import json, numpy as np
P=['naive','contextual','crag','crag2','graphrag']; Q={q['qid']:q for q in json.load(open('data/questions_v2.json'))}
J={p:{r['qid']:r for r in map(json.loads,open(f'results/nim/judge_{p}.jsonl')) if r['parsed']} for p in P}
G={p:{r['qid']:r for r in map(json.loads,open(f'results/nim/e2e_{p}.jsonl'))} for p in P}
common=sorted(set.intersection(*[set(J[p]) for p in P])); rng=np.random.default_rng(42)
def ci(x):
    x=np.array(x,float); b=[rng.choice(x,len(x)).mean() for _ in range(1000)]; return f"{x.mean():.3f} ({np.percentile(b,2.5):.2f}–{np.percentile(b,97.5):.2f})"
out=[f"Common judged subset: N={len(common)} ({sum(q[0]=='m' for q in common)} multi-hop, {sum(q[0]=='p' for q in common)} paraphrase, {sum(q[0]=='q' for q in common)} original)\n",
"| Pipeline | N | Judge correct | Judge faithful | Relevance 1–5 | Answer keys present | Judge–keys agree |","|---|---|---|---|---|---|---|"]
for p in P:
    c=[J[p][q]['correct'] for q in common]; k=[bool(G[p][q].get('evidence_in_answer')) for q in common]
    out.append(f"| {p} | {len(common)} | {ci(c)} | {ci([J[p][q]['faithful'] for q in common])} | {np.mean([J[p][q]['relevance'] for q in common]):.2f} | {ci(k)} | {np.mean([a==b for a,b in zip(c,k)]):.3f} |")
open('results/nim/common_subset.md','w').write("\n".join(out)+"\n"); print("\n".join(out)); json.dump(common,open('results/nim/common_subset_qids.json','w'))
