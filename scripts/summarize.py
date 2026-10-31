"""Aggregate results/e2e_*.jsonl -> results/e2e_summary.json/.csv + markdown table + plot."""
import json, sys, numpy as np, csv
sys.path.insert(0, "src"); import metrics as M
rows = []
for p in ["naive", "contextual", "crag", "graphrag"]:
    try: R = [json.loads(l) for l in open(f"results/e2e_{p}.jsonl")]
    except FileNotFoundError: continue
    f = lambda k: [float(r[k]) for r in R]
    row = dict(pipeline=p, n=len(R), recall5=np.mean(f("recall5")), mrr10=np.mean(f("mrr10")),
               judge_correct=np.mean(f("judge_correct")), judge_faithful=np.mean(f("judge_faithful")),
               token_f1=np.mean(f("token_f1")), evidence_in_answer=np.mean(f("evidence_in_answer")),
               judge_parse_rate=np.mean(f("judge_parsed")), p50_s=np.percentile(f("latency_s"), 50), p95_s=np.percentile(f("latency_s"), 95),
               judge_correct_ci=M.bootstrap_ci(f("judge_correct")), token_f1_ci=M.bootstrap_ci(f("token_f1")))
    if p == "crag":
        row["rewrites"] = sum(r["trace"].get("rewrite") is not None for r in R); row["abstentions"] = sum(r["trace"].get("fallback", False) for r in R)
    rows.append(row)
json.dump(rows, open("results/e2e_summary.json", "w"), indent=1, default=float)
with open("results/e2e_summary.csv", "w") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) + ["rewrites", "abstentions"]); w.writeheader(); [w.writerow(r) for r in rows]
md = "| Pipeline | n | Recall@5 | MRR@10 | Judge correct (95% CI) | Judge faithful | Token-F1 (95% CI) | Evidence in answer | p50 s | p95 s |\n|---|---|---|---|---|---|---|---|---|---|\n"
for r in rows:
    md += f"| {r['pipeline']} | {r['n']} | {r['recall5']:.3f} | {r['mrr10']:.3f} | {r['judge_correct']:.3f} ({r['judge_correct_ci'][0]:.2f}–{r['judge_correct_ci'][1]:.2f}) | {r['judge_faithful']:.3f} | {r['token_f1']:.3f} ({r['token_f1_ci'][0]:.2f}–{r['token_f1_ci'][1]:.2f}) | {r['evidence_in_answer']:.3f} | {r['p50_s']:.1f} | {r['p95_s']:.1f} |\n"
open("results/e2e_table.md", "w").write(md); print(md)
for r in rows:
    if "rewrites" in r: print("CRAG rewrites", r["rewrites"], "abstentions", r["abstentions"])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ks = ["recall5", "mrr10", "judge_correct", "judge_faithful", "token_f1"]; x = np.arange(len(ks))
for i, r in enumerate(rows): plt.bar(x + i*0.2, [r[k] for k in ks], 0.2, label=r["pipeline"])
plt.xticks(x + 0.3, ks); plt.ylim(0, 1.05); plt.legend(); plt.title("German RAG lab: 4 pipelines (48 Qs)"); plt.tight_layout(); plt.savefig("results/e2e_plot.png", dpi=120)
