"""Exploratory: fine-tuned claim verifiers (v5full, v5cf, med64) next to the best answer-level stack, per medical subset."""
import json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "analysis"); sys.path.insert(0, "code")
import claims_eval as E
from claims_common import load_jsonl
from v5_eval import boot_delta, v_features
rng = np.random.RandomState(11)
VER = {"med64": "output/claims/full_{t}_ft.jsonl", "v5full": "output/v5/full_{t}.jsonl", "v5cf": "output/v5/cf_{t}.jsonl"}
ADA = ["v1", "v2", "v3", "v3full", "v4", "v4rt"]
for name, tp, tag, suf, types in (("MedHallu", "data_v3/test_v3.jsonl", "test_v3", "", None),
                                  ("CovidQA", "data_halubench/test.jsonl", "halubench", "_focus", ("covidQA",)),
                                  ("PubMedQA", "data_halubench/test.jsonl", "halubench", "_focus", ("pubmedQA",))):
    rows = load_jsonl(tp)
    recs = [r for r in load_jsonl(f"output/claims/full_{tag}{suf}.jsonl") if types is None or r.get("type") in types]
    ids = [r["id"] for r in recs]
    y = np.array([r["gold"] == "Hallucinated" for r in recs], float)
    F = np.array([E.claim_features(r) for r in recs])
    cl = np.column_stack([F[:, E.FEATURES.index("mean_lo_unsup")], F[:, E.FEATURES.index("max_lo_unsup_reasoned")]])
    m = {k: np.array([json.load(open(f"output/eval_{k}_on_{tag}.json"))["preds"][i]["margin"] for i in ids]) for k in ["base"] + ADA}
    groups = E.groups_of(rows, ids); folds = E.fold_of(groups)
    ref = E.cv_predict(np.column_stack([m["base"], m["v4"], cl]), y, folds)
    ref_all = E.cv_predict(np.column_stack([m[k] for k in ["base"] + ADA] + [cl]), y, folds)
    out = [f"{name}: core3+v4 {roc_auc_score(y, ref):.3f} | core3+all {roc_auc_score(y, ref_all):.3f}"]
    for v, pat in VER.items():
        path = pat.format(t=tag)
        if not os.path.exists(path):
            continue
        vr = {r["id"]: r for r in load_jsonl(path)}
        V = np.array([v_features(vr[i]) for i in ids])
        p = E.cv_predict(np.column_stack([m["base"], m["v4"], cl, V]), y, folds)
        pa = E.cv_predict(np.column_stack([m[k] for k in ["base"] + ADA] + [cl, V]), y, folds)
        d = boot_delta(y.astype(int), ref, p, groups, rng); da = boot_delta(y.astype(int), ref_all, pa, groups, rng)
        out.append(f"+{v}: {roc_auc_score(y, p):.3f}/{((p >= .5) == y).mean():.3f} [{d[0]:+.3f},{d[1]:+.3f}]; all+{v} {roc_auc_score(y, pa):.3f}/{((pa >= .5) == y).mean():.3f} [{da[0]:+.3f},{da[1]:+.3f}]")
    print(" | ".join(out))
