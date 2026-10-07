"""Accuracy comparison of all detectors on the three test sets.

  default   the detector's own decision: answer-level margin > 0; claim-level:
            some claim more likely unsupported than supported (log-odds > 0)
  cv        5-fold grouped CV: a logistic calibrator (and, for balanced
            accuracy, a decision threshold) is fitted on four folds and
            applied to the fifth; every number is out-of-fold
Accuracy and balanced accuracy (mean of per-class accuracy; chance = 0.5).
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import claims_eval as E
from claims_common import load_jsonl
from paths import ROOT

SETS = {"MedHallu": ("data_v3/test_v3.jsonl", "test_v3", ""),
        "RAGTruth": ("data_ragtruth/test_qa.jsonl", "ragtruth", "_focus"),
        "HaluBench": ("data_halubench/test.jsonl", "halubench", "_focus")}


def bal(pred, y):
    return 0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean())


def cv_decisions(X, y, folds):
    """Out-of-fold calibrated probabilities, plus decisions at a threshold that
    maximises balanced accuracy on the training folds."""
    p = np.zeros(len(y)); dec = np.zeros(len(y))
    for k in range(E.K):
        tr, te = folds != k, folds == k
        f = E.fit_logreg(X[tr], y[tr])
        ptr, p[te] = f(X[tr]), f(X[te])
        cands = np.unique(np.round(ptr, 3))
        t = max(cands, key=lambda c: bal((ptr >= c).astype(int), y[tr]))
        dec[te] = p[te] >= t
    return p, dec.astype(int)


def main():
    zi = E.FEATURES.index("max_lo_unsup")
    for name, (tp, tag, suffix) in SETS.items():
        rows = load_jsonl(f"{ROOT}/{tp}")
        R = load_jsonl(f"{ROOT}/output/claims/full_{tag}{suffix}.jsonl")
        ids = [r["id"] for r in R]
        y = np.array([r["gold"] == "Hallucinated" for r in R], float)
        T = np.array([r.get("type") for r in R])
        folds = E.fold_of(E.groups_of(rows, ids))
        X = np.array([E.claim_features(r) for r in R])
        sig = {}
        for m in ("base", "v1", "v3", "v4"):
            pr = json.load(open(f"{ROOT}/output/eval_{m}_on_{tag}.json"))["preds"]
            sig[f"answer-level {m}"] = (np.array([pr[i]["margin"] for i in ids])[:, None], None)
        b = sig["answer-level base"][0]
        sig["claims (zero-shot)"] = (X, (X[:, zi] > 0).astype(int))
        sig["claims + base fused"] = (np.hstack([X, b]), None)
        slices = {"ALL": np.ones(len(y), bool)}
        if name == "MedHallu":
            slices["original"] = np.isin(T, ("gt", "hallucinated"))
        print(f"\n== {name}  (n={len(y)}, hallucinated {y.mean():.0%}; always-'not hallucinated' accuracy {1 - y.mean():.3f})")
        for sl, m in slices.items():
            print(f"  [{sl}]  {'method':24s}{'acc default':>12s}{'bal default':>12s}{'acc cv':>9s}{'bal cv':>9s}")
            for label, (feat, default) in sig.items():
                if default is None:
                    default = (feat[:, 0] > 0).astype(int) if feat.shape[1] == 1 else None
                p, dec = cv_decisions(feat, y, folds)
                acc_cv = ((p >= 0.5) == y)[m].mean()
                bal_cv = bal(dec[m], y[m])
                d_acc = f"{(default[m] == y[m]).mean():12.3f}" if default is not None else "           -"
                d_bal = f"{bal(default[m], y[m]):12.3f}" if default is not None else "           -"
                print(f"        {label:24s}{d_acc}{d_bal}{acc_cv:9.3f}{bal_cv:9.3f}")


if __name__ == "__main__":
    main()
