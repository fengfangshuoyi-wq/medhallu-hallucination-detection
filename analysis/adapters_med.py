import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "analysis"); sys.path.insert(0, "code")
import claims_eval as E
from claims_common import load_jsonl
MODELS = ["base", "v1", "v2", "v3", "v3full", "v4", "v4rt"]
for name, tp, tag, suf, types in (("MedHallu", "data_v3/test_v3.jsonl", "test_v3", "", None),
                                  ("CovidQA", "data_halubench/test.jsonl", "halubench", "_focus", ("covidQA",)),
                                  ("PubMedQA", "data_halubench/test.jsonl", "halubench", "_focus", ("pubmedQA",))):
    rows = load_jsonl(tp)
    recs = [r for r in load_jsonl(f"output/claims/full_{tag}{suf}.jsonl") if types is None or r.get("type") in types]
    ids = [r["id"] for r in recs]
    y = np.array([r["gold"] == "Hallucinated" for r in recs], float)
    F = np.array([E.claim_features(r) for r in recs])
    cl = np.column_stack([F[:, E.FEATURES.index("mean_lo_unsup")], F[:, E.FEATURES.index("max_lo_unsup_reasoned")]])
    m = {k: np.array([json.load(open(f"output/eval_{k}_on_{tag}.json"))["preds"][i]["margin"] for i in ids]) for k in MODELS}
    folds = E.fold_of(E.groups_of(rows, ids))
    cv = lambda X: roc_auc_score(y, E.cv_predict(X, y, folds))
    alone = {k: round(roc_auc_score(y, m[k]), 3) for k in MODELS}
    plus = {k: round(cv(np.column_stack([m["base"], m[k], cl])), 3) for k in MODELS if k != "base"}
    print(f"{name}: alone {alone}")
    print(f"{' ' * len(name)}  core3 + X {plus}  (core3 {round(cv(np.column_stack([m['base'], cl])), 3)})")
