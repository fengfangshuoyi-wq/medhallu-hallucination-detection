"""Answer-only probe: can labels be predicted WITHOUT question/knowledge?
Multinomial naive Bayes on answer unigrams+bigrams, trained on train.jsonl,
tested on test.jsonl (different source config). Pure python, no sklearn."""
import json, math, re, collections, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from paths import ROOT
D = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/data/"
def ans(p): return p.split("### Answer:\n")[1].split("\n\n### Response")[0]
def feats(a):
    w = re.findall(r"[a-z0-9]+|[^\sa-z0-9]", a.lower())
    return w + [w[i]+"_"+w[i+1] for i in range(len(w)-1)] + ["LEN%d" % min(len(w)//8, 12)]
def load(f): return [(feats(ans(r["prompt"])), r["completion"]) for r in map(json.loads, open(D+f))]
tr, te = load("train.jsonl"), load(sys.argv[2] if len(sys.argv) > 2 else "test.jsonl")
cnt = {l: collections.Counter() for l in ("Hallucinated", "Not Hallucinated")}
prior = collections.Counter(l for _, l in tr)
for f, l in tr: cnt[l].update(f)
V = len(set(cnt["Hallucinated"]) | set(cnt["Not Hallucinated"]))
tot = {l: sum(c.values()) for l, c in cnt.items()}
def score(f, l): return math.log(prior[l]) + sum(math.log((cnt[l][x]+1)/(tot[l]+V)) for x in f)
ok = sum(max(cnt, key=lambda l: score(f, l)) == g for f, g in te)
print(f"answer-only naive Bayes: test acc = {ok/len(te):.3f}  (n={len(te)})")
# top discriminative tokens
lr = {x: math.log((cnt["Hallucinated"][x]+1)/(tot["Hallucinated"]+V)) - math.log((cnt["Not Hallucinated"][x]+1)/(tot["Not Hallucinated"]+V))
      for x in set(cnt["Hallucinated"]) | set(cnt["Not Hallucinated"]) if cnt["Hallucinated"][x]+cnt["Not Hallucinated"][x] > 100}
s = sorted(lr, key=lr.get)
print("most 'Not Hallucinated' tokens:", s[:20])
print("most 'Hallucinated' tokens:   ", s[-20:])
