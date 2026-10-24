"""Step 1 (answer-level judgment) variants inside the calibrator, medical data only.

Answer-level scores: output/eval_<name>_on_<tag>.json (margin per test row): base (untuned),
v1..v4rt (fine-tuned, Weeks 7-8), v6 (answer-level counterfactuals), reasoned (untuned,
reason then verdict). Claim features: share of unsupported claims + worst claim (reasoned),
as in core3. Pre-registered comparisons (2026-10-25, before v6 / reasoned results existed):
core3, core3 + v4, core3 + v6, core3 + reasoned. Everything else is exploratory.
Calibrators: logistic regression (as before) and, exploratory, gradient boosting (depth 2).
5-fold grouped CV, out-of-fold; paired bootstrap ΔAUC vs core3. -> analysis/step1_eval.json
"""
import json, os, sys
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import claims_eval as E
from claims_common import load_jsonl
from paths import ROOT
from v5_eval import boot_delta

SETS = (("MedHallu", "data_v3/test_v3.jsonl", "test_v3", "", None),
        ("CovidQA", "data_halubench/test.jsonl", "halubench", "_focus", ("covidQA",)),
        ("PubMedQA", "data_halubench/test.jsonl", "halubench", "_focus", ("pubmedQA",)))
PLAN = [("core3", ["base"]), ("core3 + v4", ["base", "v4"]), ("core3 + v6", ["base", "v6"]),
        ("core3 + reasoned", ["base", "reasoned"]),
        ("core3 + v4 + v6", ["base", "v4", "v6"]), ("core3 + v6 + reasoned", ["base", "v6", "reasoned"]),
        ("core3 + v4 + reasoned", ["base", "v4", "reasoned"])]


def gb_cv(X, y, folds):
    out = np.zeros(len(y))
    for k in range(E.K):
        tr, te = folds != k, folds == k
        m = GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)
        out[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


def main():
    rng = np.random.RandomState(11)
    res = {}
    for name, tp, tag, suf, types in SETS:
        rows = load_jsonl(f"{ROOT}/{tp}")
        recs = [r for r in load_jsonl(f"{ROOT}/output/claims/full_{tag}{suf}.jsonl") if types is None or r.get("type") in types]
        ids = [r["id"] for r in recs]
        y = np.array([r["gold"] == "Hallucinated" for r in recs], float)
        F = np.array([E.claim_features(r) for r in recs])
        cl = np.column_stack([F[:, E.FEATURES.index("mean_lo_unsup")], F[:, E.FEATURES.index("max_lo_unsup_reasoned")]])
        scores = {}
        for s in ("base", "v1", "v2", "v3", "v4", "v4rt", "v6", "reasoned"):
            p = f"{ROOT}/output/eval_{s}_on_{tag}.json"
            if os.path.exists(p):
                preds = json.load(open(p))["preds"]
                if all(preds[i] is not None for i in ids):
                    scores[s] = np.array([preds[i]["margin"] for i in ids])
        groups = E.groups_of(rows, ids); folds = E.fold_of(groups)
        r = {"n": int(len(y)), "alone": {s: float(roc_auc_score(y, v)) for s, v in scores.items()}, "lr": {}, "gb": {}}
        base_lr = None
        for label, need in PLAN:
            if not all(s in scores for s in need):
                continue
            X = np.column_stack([scores[s] for s in need] + [cl])
            p_lr, p_gb = E.cv_predict(X, y, folds), gb_cv(X, y.astype(int), folds)
            if label == "core3":
                base_lr = p_lr
            for kind, p in (("lr", p_lr), ("gb", p_gb)):
                r[kind][label] = {"auc": float(roc_auc_score(y, p)), "acc": float(((p >= .5) == y).mean()), "ece": float(E.ece(p, y))}
            if label != "core3":
                r["lr"][label]["delta_ci_vs_core3"] = boot_delta(y.astype(int), base_lr, p_lr, groups, rng)
        res[name] = r
        print(f"\n== {name} (n={len(y)}) alone: " + ", ".join(f"{k} {v:.3f}" for k, v in r["alone"].items()))
        for label in r["lr"]:
            a, g = r["lr"][label], r["gb"][label]
            ci = a.get("delta_ci_vs_core3")
            print(f"  {label:<24} LR AUC {a['auc']:.3f} acc {a['acc']:.3f} ECE {a['ece']:.3f}"
                  + (f"  Δ CI [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "") + f" | GB AUC {g['auc']:.3f} acc {g['acc']:.3f}")
    json.dump(res, open(f"{ROOT}/analysis/step1_eval.json", "w"), indent=2)


if __name__ == "__main__":
    main()
