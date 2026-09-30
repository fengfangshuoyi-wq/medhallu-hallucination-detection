"""Is the RAGTruth result driven by generator style?

1. Answer-only probe fit on RAGTruth TRAIN (v4 training data), tested on
   RAGTruth test: how much of the label is readable from the response alone.
2. Generator-only baseline: predict with the generator's train-set
   hallucination rate. AUC of that = how far "who wrote it" gets you.
3. Within-generator AUC of each model: style of the generator is constant
   inside a group, so what is left is real detection.
"""
import json, os, sys
from collections import defaultdict

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, HERE)
from nb_probe import NB, load_jsonl
from bootstrap_ci import auroc
from paths import ROOT

R = ROOT
test = load_jsonl(f"{R}/data_ragtruth/test_qa.jsonl")
gold = [r["completion"] == "Hallucinated" for r in test]
gen = [r["type"] for r in test]

def auc(scores, idx=None):
    idx = range(len(scores)) if idx is None else idx
    p = [scores[i] for i in idx if gold[i]]; n = [scores[i] for i in idx if not gold[i]]
    return auroc(p, n) if p and n else float("nan")

rt_train = [r for r in load_jsonl(f"{R}/data_v4rt/train.jsonl")]
nb = NB().fit(rt_train)
probe = [nb.logodds_h(r) for r in test]
rt_qa = [r for r in rt_train if r["type"] == "rt_QA"]
nb_qa = NB().fit(rt_qa)
probe_qa = [nb_qa.logodds_h(r) for r in test]

df = pd.read_parquet(f"{R}/data_ragtruth/train.parquet")
df = df[(df.quality == "good") & (df.task_type == "QA")]
df["h"] = df.hallucination_labels_processed.map(lambda d: (d["evident_conflict"] + d["baseless_info"]) > 0)
rate = df.groupby("model").h.mean().to_dict()
genscore = [rate[g] for g in gen]

print("RAGTruth QA test, AUC")
print(f"  answer-only probe (fit RAGTruth train, all tasks): {auc(probe):.3f}")
print(f"  answer-only probe (fit RAGTruth train, QA only)  : {auc(probe_qa):.3f}")
print(f"  generator identity only (train halluc. rate)     : {auc(genscore):.3f}")

models = ["base", "v1", "v3", "v4rt", "v4"]
preds = {m: [x["margin"] for x in json.load(open(f"{R}/output/eval_{m}_on_ragtruth.json"))["preds"]] for m in models}
groups = defaultdict(list)
for i, g in enumerate(gen):
    groups[g].append(i)
print("\nwithin-generator AUC (generator style held constant)")
print(f"  {'generator':<22}{'n_H/n':>9}" + "".join(f"{m:>8}" for m in models) + f"{'probe':>8}")
for g, idx in sorted(groups.items(), key=lambda x: -sum(gold[i] for i in x[1])):
    nh = sum(gold[i] for i in idx)
    if nh < 5:
        print(f"  {g:<22}{nh:>4}/{len(idx):<4}  (too few hallucinations)"); continue
    print(f"  {g:<22}{nh:>4}/{len(idx):<4}" + "".join(f"{auc(preds[m], idx):>8.3f}" for m in models) + f"{auc(probe, idx):>8.3f}")
# pooled within-generator: average of per-generator AUC weighted by #pos*#neg
print("\n  macro within-generator (gens with >=5 H):")
ok = [idx for idx in groups.values() if sum(gold[i] for i in idx) >= 5]
for m in models + ["probe"]:
    s = probe if m == "probe" else preds[m]
    w = [sum(gold[i] for i in idx) * sum(not gold[i] for i in idx) for idx in ok]
    print(f"    {m:<6} {sum(auc(s, idx) * wi for idx, wi in zip(ok, w)) / sum(w):.3f}   (overall {auc(s):.3f})")
