"""Would a fine-tuned answer-level judge (v1 / v4) help inside core3? Medical data only."""
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "analysis"); sys.path.insert(0, "code")
import claims_eval as E
from claims_common import load_jsonl
from v5_eval import boot_delta
rng = np.random.RandomState(42)
res = {}
for name, tp, tag, suf, types in (("MedHallu", "data_v3/test_v3.jsonl", "test_v3", "", None),
                                  ("CovidQA", "data_halubench/test.jsonl", "halubench", "_focus", ("covidQA",)),
                                  ("PubMedQA", "data_halubench/test.jsonl", "halubench", "_focus", ("pubmedQA",))):
    rows = load_jsonl(tp)
    recs = [r for r in load_jsonl(f"output/claims/full_{tag}{suf}.jsonl") if types is None or r.get("type") in types]
    ids = [r["id"] for r in recs]
    y = np.array([r["gold"] == "Hallucinated" for r in recs], float)
    F = np.array([E.claim_features(r) for r in recs])
    claims2 = np.column_stack([F[:, E.FEATURES.index("mean_lo_unsup")], F[:, E.FEATURES.index("max_lo_unsup_reasoned")]])
    m = {k: np.array([json.load(open(f"output/eval_{k}_on_{tag}.json"))["preds"][i]["margin"] for i in ids]) for k in ("base", "v1", "v4")}
    groups = E.groups_of(rows, ids); folds = E.fold_of(groups)
    cv = lambda X: E.cv_predict(X, y, folds)
    p = {"answer-level alone: base": cv(m["base"][:, None]), "answer-level alone: v1": cv(m["v1"][:, None]),
         "answer-level alone: v4": cv(m["v4"][:, None]),
         "core3 (base + 2 claim features)": cv(np.column_stack([m["base"], claims2])),
         "core3 with v4 instead of base": cv(np.column_stack([m["v4"], claims2])),
         "core3 + v4 (4 features)": cv(np.column_stack([m["base"], m["v4"], claims2]))}
    res[name] = {k: float(roc_auc_score(y, v)) for k, v in p.items()}
    for k in ("core3 with v4 instead of base", "core3 + v4 (4 features)"):
        res[name][k + " delta CI"] = boot_delta(y.astype(int), p["core3 (base + 2 claim features)"], p[k], groups, rng)
    print(f"\n== {name} (n={len(y)})")
    for k, v in res[name].items():
        print(f"  {k:<40} {v if isinstance(v, list) else round(v, 3)}")
json.dump(res, open("analysis/answer_level_ft.json", "w"), indent=2)
