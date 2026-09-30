"""First diagnosis of the Week 7 result (v1, 99.4%).

Checks train/test overlap (questions, knowledge, answers) and simple answer
surface statistics per label (length, yes/no start, trailing period), plus a
length-only baseline. Found: no leakage, but ground-truth answers are longer
and a length threshold alone reaches 71.7% -- the first sign of a shortcut.
"""
import collections, json, os, re, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from paths import ROOT
D=f"{ROOT}/data/"
def load(p): return [json.loads(l) for l in open(D+p)]
def parse(p):
    q=p.split("### Question:\n")[1].split("\n\n### Knowledge")[0]
    k=p.split("### Knowledge:\n")[1].split("\n\n### Answer")[0]
    a=p.split("### Answer:\n")[1].split("\n\n### Response")[0]
    return q,k,a
tr,va,te=load("train.jsonl"),load("val.jsonl"),load("test.jsonl")
P={n:[(*parse(r["prompt"]),r["completion"]) for r in s] for n,s in [("train",tr),("val",va),("test",te)]}
trq={x[0].strip().lower() for x in P["train"]}; trk={x[1][:200] for x in P["train"]}
teq={x[0].strip().lower() for x in P["test"]}; tek={x[1][:200] for x in P["test"]}
print("question overlap train/test:",len(trq&teq),"/",len(teq))
print("knowledge overlap train/test:",len(trk&tek),"/",len(tek))
tra={x[2].strip().lower() for x in P["train"]}
print("exact answer overlap train/test:",sum(1 for x in P["test"] if x[2].strip().lower() in tra))
for n in P:
    print("==",n)
    for lab in ["Not Hallucinated","Hallucinated"]:
        A=[x[2] for x in P[n] if x[3]==lab]
        L=[len(a.split()) for a in A]
        yes=sum(1 for a in A if re.match(r"^\s*(yes|no)\b",a,re.I))
        print(f"  {lab:17s} n={len(A)} words med={st.median(L)} mean={st.mean(L):.1f}  startsYes/No={yes/len(A):.2f}  endsPeriod={sum(a.strip().endswith('.') for a in A)/len(A):.2f}")
# simple length-only classifier: within each question pair, the longer answer = ?
for n in P:
    rows=P[n]; byq=collections.defaultdict(dict)
    for q,k,a,l in rows: byq[q+k[:50]][l]=a
    pairs=[v for v in byq.values() if len(v)==2]
    longer_gt=sum(len(v["Not Hallucinated"])>len(v["Hallucinated"]) for v in pairs)
    print(n,"pairs",len(pairs),"GT longer than hallucinated:",round(longer_gt/len(pairs),3))
# single-threshold length classifier on test (unpaired)
import itertools
tl=[(len(x[2].split()),x[3]) for x in P["test"]]
best=max(((sum((w>t)==(l=="Not Hallucinated") for w,l in tl)/len(tl)),t) for t in range(1,80))
print("test: best unpaired length-threshold acc=%.3f at >%d words => GT"%best)
print("\nSAMPLE test pair:")
q,k,a,l=P["test"][0]; print(l,"|",a[:300]); q,k,a,l=P["test"][1]; print(l,"|",a[:300])
q,k,a,l=P["train"][0]; print("train",l,"|",a[:300])
