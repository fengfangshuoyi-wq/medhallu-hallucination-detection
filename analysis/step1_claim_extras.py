"""Exploratory: does the worst claim over ALL claims (not only numeric ones) add to core3 + v4?
Missed PubMedQA hallucinations often have one claim the verifier rejects (p_sup ~ 0) that the
mean over claims dilutes."""
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "analysis"); sys.path.insert(0, "code")
import claims_eval as E
from claims_common import load_jsonl
from v5_eval import boot_delta
rng = np.random.RandomState(11)
def extra(rec):
    eps = 1e-7
    s = np.clip(np.array([E.view(c, "mean")[0] for c in rec["claims"]]), eps, 1 - eps)
    lo = np.sort(np.log(1 - s) - np.log(s))[::-1]
    return [lo[0], lo[1] if len(lo) > 1 else lo[0], float((s < 0.1).sum()), float((s < 0.1).mean())]
NAMES = ["max_lo_unsup", "second_lo_unsup", "n_rejected", "share_rejected"]
for name, tp, tag, suf, types in (("MedHallu", "data_v3/test_v3.jsonl", "test_v3", "", None),
                                  ("CovidQA", "data_halubench/test.jsonl", "halubench", "_focus", ("covidQA",)),
                                  ("PubMedQA", "data_halubench/test.jsonl", "halubench", "_focus", ("pubmedQA",))):
    rows = load_jsonl(tp)
    recs = [r for r in load_jsonl(f"output/claims/full_{tag}{suf}.jsonl") if types is None or r.get("type") in types]
    ids = [r["id"] for r in recs]
    y = np.array([r["gold"] == "Hallucinated" for r in recs], float)
    F = np.array([E.claim_features(r) for r in recs])
    cl = np.column_stack([F[:, E.FEATURES.index("mean_lo_unsup")], F[:, E.FEATURES.index("max_lo_unsup_reasoned")]])
    X2 = np.array([extra(r) for r in recs])
    m = {k: np.array([json.load(open(f"output/eval_{k}_on_{tag}.json"))["preds"][i]["margin"] for i in ids]) for k in ("base", "v4")}
    groups = E.groups_of(rows, ids); folds = E.fold_of(groups)
    base = np.column_stack([m["base"], m["v4"], cl])
    p0 = E.cv_predict(base, y, folds)
    out = [f"{name}: core3+v4 {roc_auc_score(y, p0):.3f}/{((p0 >= .5) == y).mean():.3f}"]
    for j, n in enumerate(NAMES):
        p = E.cv_predict(np.column_stack([base, X2[:, j]]), y, folds)
        d = boot_delta(y.astype(int), p0, p, groups, rng)
        out.append(f"+{n} {roc_auc_score(y, p):.3f}/{((p >= .5) == y).mean():.3f} [{d[0]:+.3f},{d[1]:+.3f}]")
    print(" | ".join(out))
