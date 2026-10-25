"""How many labelled answers from a new medical source does the calibrator need?

For each medical test set (as a stand-in for the agent's answers): take n labelled answers
(whole question groups, 30 repeats), fit the LR calibrator either on those n alone ("target
only") or on the other two sets plus the n with the same total weight as one set ("pooled"),
and score the remaining answers of that set. n = 0 is leave-one-dataset-out.
-> analysis/label_budget.json
"""
import json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import claims_eval as E
from claims_common import load_jsonl
from paths import ROOT

SETS = (("MedHallu", "data_v3/test_v3.jsonl", "test_v3", "", None),
        ("CovidQA", "data_halubench/test.jsonl", "halubench", "_focus", ("covidQA",)),
        ("PubMedQA", "data_halubench/test.jsonl", "halubench", "_focus", ("pubmedQA",)))
STACKS = {"core3": ["base"], "core3 + v4": ["base", "v4"]}
BUDGETS = (0, 25, 50, 100, 200)
REPEATS = 30


def fit(X, y, w):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    clf = LogisticRegression(C=1.0, max_iter=5000).fit((X - mu) / sd, y, sample_weight=w)
    return lambda Z: clf.predict_proba((Z - mu) / sd)[:, 1]


def main():
    D = {}
    for name, tp, tag, suf, types in SETS:
        rows = load_jsonl(f"{ROOT}/{tp}")
        recs = [r for r in load_jsonl(f"{ROOT}/output/claims/full_{tag}{suf}.jsonl") if types is None or r.get("type") in types]
        ids = [r["id"] for r in recs]
        F = np.array([E.claim_features(r) for r in recs])
        cl = np.column_stack([F[:, E.FEATURES.index("mean_lo_unsup")], F[:, E.FEATURES.index("max_lo_unsup_reasoned")]])
        m = {k: np.array([json.load(open(f"{ROOT}/output/eval_{k}_on_{tag}.json"))["preds"][i]["margin"] for i in ids])
             for k in ("base", "v4")}
        D[name] = (m, cl, np.array([r["gold"] == "Hallucinated" for r in recs], float), E.groups_of(rows, ids))
    res = {}
    for label, need in STACKS.items():
        X = {n: np.column_stack([D[n][0][s] for s in need] + [D[n][1]]) for n in D}
        for test in D:
            y, g = D[test][2], D[test][3]
            ug = np.unique(g)
            other = [n for n in D if n != test]
            Xo, yo = np.vstack([X[n] for n in other]), np.concatenate([D[n][2] for n in other])
            wo = np.concatenate([np.full(len(D[n][2]), 1.0 / len(D[n][2])) for n in other])
            for n_lab in BUDGETS:
                rng = np.random.RandomState(0)
                cells = {"target only": [], "pooled": []}
                for _ in range(REPEATS if n_lab else 1):
                    if n_lab:
                        pick, got = [], 0
                        for gi in rng.permutation(ug):
                            pick.append(gi); got += int((g == gi).sum())
                            if got >= n_lab:
                                break
                        lab = np.isin(g, pick)
                    else:
                        lab = np.zeros(len(y), bool)
                    te = ~lab
                    kinds = {"pooled": (np.vstack([Xo, X[test][lab]]), np.concatenate([yo, y[lab]]),
                                        np.concatenate([wo, np.full(lab.sum(), 1.0 / max(1, lab.sum()))]))}
                    if n_lab and len(set(y[lab])) == 2:
                        kinds["target only"] = (X[test][lab], y[lab], np.ones(lab.sum()))
                    for k, (Xt, yt, wt) in kinds.items():
                        p = fit(Xt, yt, wt * len(yt) / wt.sum())(X[test][te])
                        cells[k].append((roc_auc_score(y[te], p), ((p >= .5) == y[te]).mean()))
                for k, v in cells.items():
                    if v:
                        a = np.array(v)
                        res.setdefault(label, {}).setdefault(test, {}).setdefault(k, {})[n_lab] = {
                            "auc": float(a[:, 0].mean()), "acc": float(a[:, 1].mean()), "acc_sd": float(a[:, 1].std())}
            print(f"{label:<11} {test:<9} " + " | ".join(
                f"n={n}: pooled {res[label][test]['pooled'][n]['auc']:.3f}/{res[label][test]['pooled'][n]['acc']:.3f}"
                + (f" target {res[label][test]['target only'][n]['auc']:.3f}/{res[label][test]['target only'][n]['acc']:.3f}"
                   if n in res[label][test].get("target only", {}) else "") for n in BUDGETS), flush=True)
    json.dump(res, open(f"{ROOT}/analysis/label_budget.json", "w"), indent=2)


if __name__ == "__main__":
    main()
