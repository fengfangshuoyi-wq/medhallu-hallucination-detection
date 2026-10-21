import json
import numpy as np
from sklearn.metrics import roc_auc_score
rows = [json.loads(l) for l in open("data_v3/test_v3.jsonl")]
zs = {json.loads(l)["id"]: json.loads(l) for l in open("output/claims/full_test_v3.jsonl")}
v5 = {json.loads(l)["id"]: json.loads(l) for l in open("output/v5/full_test_v3.jsonl")}
cf = {json.loads(l)["id"]: json.loads(l) for l in open("output/v5/cf_test_v3.jsonl")}
lo = lambda p: np.log(1 - np.clip(p, 1e-7, 1 - 1e-7)) - np.log(np.clip(p, 1e-7, 1 - 1e-7))
def psup_zs(c): return c["p_direct"][0] if "p_direct" in c else c["p_sup"]
ids = [i for i in zs if rows[i]["type"] in ("gt", "hallucinated")]
y = np.array([rows[i]["completion"] == "Hallucinated" for i in ids])
print(f"MedHallu, correct + original hallucinated answers: n={len(ids)}")
for name, get in (("zero-shot", lambda i: [psup_zs(c) for c in zs[i]["claims"]]),
                  ("v5full", lambda i: [c["p_ft"][0] for c in v5[i]["claims"]]),
                  ("v5cf", lambda i: [c["p_ft"][0] for c in cf[i]["claims"]])):
    P = [np.array(get(i)) for i in ids]
    score = np.array([lo(p).mean() for p in P])
    flagged = np.array([(p < 0.5).any() for p in P])       # at least one claim not supported
    print(f"  {name:<10} AUC {roc_auc_score(y, score):.3f} | answers with >=1 unsupported claim: "
          f"correct {flagged[~y].mean():.0%}, hallucinated {flagged[y].mean():.0%}")
