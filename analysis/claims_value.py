"""Exploratory: given v6b, how much do the claim-level steps (extraction + verification + numeric
reasoning) still add? Same protocols: per-set CV, LODO (3 test sets), transfer to the holdout."""
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "analysis"); sys.path.insert(0, "code")
import claims_eval as E
from claims_common import load_jsonl
SETS = (("MedHallu", "data_v3/test_v3.jsonl", "test_v3", "", None),
        ("CovidQA", "data_halubench/test.jsonl", "halubench", "_focus", ("covidQA",)),
        ("PubMedQA", "data_halubench/test.jsonl", "halubench", "_focus", ("pubmedQA",)),
        ("CovidQA holdout", "data_halubench/holdout.jsonl", "holdout", "_focus", ("covidQA",)),
        ("PubMedQA holdout", "data_halubench/holdout.jsonl", "holdout", "_focus", ("pubmedQA",)))
D = {}
for name, tp, tag, suf, types in SETS:
    rows = load_jsonl(tp)
    recs = [r for r in load_jsonl(f"output/claims/full_{tag}{suf}.jsonl") if types is None or r.get("type") in types]
    ids = [r["id"] for r in recs]
    F = np.array([E.claim_features(r) for r in recs])
    m = {"mean_unsup": F[:, E.FEATURES.index("mean_lo_unsup")], "worst_num": F[:, E.FEATURES.index("max_lo_unsup_reasoned")]}
    for s in ("base", "v6b"):
        m[s] = np.array([json.load(open(f"output/eval_{s}_on_{tag}.json"))["preds"][i]["margin"] for i in ids])
    D[name] = (m, np.array([r["gold"] == "Hallucinated" for r in recs], float), E.fold_of(E.groups_of(rows, ids)))
CFG = {"v6b alone": ["v6b"], "base + v6b (no claims)": ["base", "v6b"], "v6b + claims": ["v6b", "mean_unsup", "worst_num"],
       "core3 + v6b": ["base", "v6b", "mean_unsup", "worst_num"]}
TEST3 = ["MedHallu", "CovidQA", "PubMedQA"]
def fit(names, cols):
    X = np.vstack([np.column_stack([D[n][0][c] for c in cols]) for n in names]); y = np.concatenate([D[n][1] for n in names])
    w = np.concatenate([np.full(len(D[n][1]), len(y) / len(names) / len(D[n][1])) for n in names])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    clf = LogisticRegression(C=1.0, max_iter=5000).fit((X - mu) / sd, y, sample_weight=w)
    return lambda n: clf.predict_proba((np.column_stack([D[n][0][c] for c in cols]) - mu) / sd)[:, 1]
fmt = lambda p, y: f"{roc_auc_score(y, p):.3f}/{((p >= .5) == y).mean():.3f}"
for label, cols in CFG.items():
    cv = " ".join(f"{n} {fmt(E.cv_predict(np.column_stack([D[n][0][c] for c in cols]), D[n][1], D[n][2]), D[n][1])}" for n in TEST3)
    lodo = " ".join(f"{n} {fmt(fit([o for o in TEST3 if o != n], cols)(n), D[n][1])}" for n in TEST3)
    f = fit(TEST3, cols)
    ho = " ".join(f"{n} {fmt(f(n), D[n][1])}" for n in ("CovidQA holdout", "PubMedQA holdout"))
    print(f"{label:<24} CV: {cv}\n{'':<24} LODO: {lodo}\n{'':<24} holdout: {ho}")
