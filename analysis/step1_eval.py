"""Step 1 (answer-level judgment) variants inside the calibrator, medical data only.

Answer-level scores: output/eval_<name>_on_<tag>.json (margin per test row): base (untuned),
v1..v4rt (fine-tuned, Weeks 7-8), v6 / v6b (answer-level counterfactuals; v6b adds supported
additions as controls for fabricated ones), reasoned (untuned,
reason then verdict), zs_* (untuned, four direct chat-format prompts; direct4 = their mean),
v7 (v4's data fine-tuned in that chat format; v7 = mean over the same four prompts),
revise (untuned minimal correction of the answer: shares of words replaced / deleted, Yes/No flip).
Claim features: share of unsupported claims + worst claim (reasoned), as in core3; "[num2]"
uses the revised numeric reasoning prompt (output/claims/*_num2.jsonl).
Pre-registered comparisons, fixed before their results existed (2026-10-25): core3, core3 + v4,
core3 + v6, core3 + reasoned (morning); core3 + direct4, core3 [num2] (10:40); core3 + revise,
core3 + v4 + revise (10:50); core3 + v6b (11:10); core3 + v7 (11:40); core3 + reasonedsc
(11:50; reasoned judge, 4 sampled reasonings). Everything
else is exploratory. Calibrators: logistic regression (as before) and, exploratory, gradient
boosting (depth 2). 5-fold grouped CV, out-of-fold; paired bootstrap ΔAUC vs core3.
Also leave-one-dataset-out (LODO): the LR calibrator is fitted on the other two medical sets
(equal weight per set) and applied to the third without any of its labels -- what deploying on
the agent looks like before its answers are labelled. Per-set CV alone overstated stacking:
core3 + all adapters reached 0.949 on PubMedQA in CV but 0.918 (acc 0.72) under LODO.
-> analysis/step1_eval.json
"""
import json, os, sys
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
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
ADAPTERS = ["v1", "v2", "v3", "v3full", "v4", "v4rt"]
ZS = ["zs_dq", "zs_dqswap", "zs_qd", "zs_unsup"]
# (label, answer-level scores, claim features); core3 must come first
PLAN = [("core3", ["base"], "orig"),
        ("core3 + v4", ["base", "v4"], "orig"), ("core3 + v6", ["base", "v6"], "orig"),
        ("core3 + reasoned", ["base", "reasoned"], "orig"), ("core3 + direct4", ["base", "direct4"], "orig"),
        ("core3 [num2]", ["base"], "num2"), ("core3 + v6b", ["base", "v6b"], "orig"),
        ("core3 + v7", ["base", "v7"], "orig"), ("core3 + reasonedsc", ["base", "reasonedsc"], "orig"),
        ("core3 + revise", ["base", "rev_sub", "rev_del", "rev_flip"], "orig"),
        ("core3 + v4 + revise", ["base", "v4", "rev_sub", "rev_del", "rev_flip"], "orig"),
        # exploratory
        ("direct4 instead of base", ["direct4"], "orig"),
        ("zero-shot: core3 + direct4 + reasoned", ["base", "direct4", "reasoned"], "orig"),
        ("zero-shot: core3 + direct4 + reasoned [num2]", ["base", "direct4", "reasoned"], "num2"),
        ("zero-shot: core3 + direct4 + reasonedsc", ["base", "direct4", "reasonedsc"], "orig"),
        ("zero-shot: core3 + direct4 + reasoned + revise", ["base", "direct4", "reasoned", "rev_sub", "rev_del", "rev_flip"], "orig"),
        ("core3 + v4 + direct4 + reasoned", ["base", "v4", "direct4", "reasoned"], "orig"),
        ("core3 + v7 + direct4 + reasoned", ["base", "v7", "direct4", "reasoned"], "orig"),
        ("core3 + v4 + v7", ["base", "v4", "v7"], "orig"),
        ("core3 + v4 + v6", ["base", "v4", "v6"], "orig"), ("core3 + v4 + v6b", ["base", "v4", "v6b"], "orig"),
        ("core3 + v6 + v6b", ["base", "v6", "v6b"], "orig"), ("core3 + v8", ["base", "v8"], "orig"), ("core3 + v6b + direct4", ["base", "v6b", "direct4"], "orig"),
        ("core3 + v6b + direct4 + reasoned", ["base", "v6b", "direct4", "reasoned"], "orig"), ("core3 + v6 + reasoned", ["base", "v6", "reasoned"], "orig"),
        ("core3 + v4 + reasoned", ["base", "v4", "reasoned"], "orig"),
        ("core3 + v4 + direct4", ["base", "v4", "direct4"], "orig"), ("core3 + v4 [num2]", ["base", "v4"], "num2"),
        ("core3 + all adapters", ["base"] + ADAPTERS, "orig"),
        ("core3 + all adapters + v6", ["base"] + ADAPTERS + ["v6"], "orig"),
        ("core3 + all adapters + v6 + reasoned + direct4", ["base"] + ADAPTERS + ["v6", "reasoned", "direct4"], "orig"),
        ("core3 + all adapters + revise", ["base"] + ADAPTERS + ["rev_sub", "rev_del", "rev_flip"], "orig")]


def gb_cv(X, y, folds):
    out = np.zeros(len(y))
    for k in range(E.K):
        tr, te = folds != k, folds == k
        m = GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)
        out[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


def claim_cols(path, types):
    if not os.path.exists(path):
        return None, None
    recs = [r for r in load_jsonl(path) if types is None or r.get("type") in types]
    F = np.array([E.claim_features(r) for r in recs])
    cols = np.column_stack([F[:, E.FEATURES.index("mean_lo_unsup")], F[:, E.FEATURES.index("max_lo_unsup_reasoned")]])
    return recs, cols


def lodo(data):
    """data[set] = (scores, claims, y). LR on the other two sets, equal weight per set."""
    out = {}
    for label, need, src in PLAN:
        if not all(all(s in d[0] for s in need) and src in d[1] for d in data.values()):
            continue
        X = lambda n: np.column_stack([data[n][0][s] for s in need] + [data[n][1][src]])
        for test in data:
            tr = [n for n in data if n != test]
            Xtr, ytr = np.vstack([X(n) for n in tr]), np.concatenate([data[n][2] for n in tr])
            w = np.concatenate([np.full(len(data[n][2]), len(ytr) / len(tr) / len(data[n][2])) for n in tr])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
            clf = LogisticRegression(C=1.0, max_iter=5000).fit((Xtr - mu) / sd, ytr, sample_weight=w)
            p, y = clf.predict_proba((X(test) - mu) / sd)[:, 1], data[test][2]
            out.setdefault(test, {})[label] = {"auc": float(roc_auc_score(y, p)), "acc": float(((p >= .5) == y).mean()),
                                               "ece": float(E.ece(p, y))}
    return out


def main():
    rng = np.random.RandomState(11)
    res, data = {}, {}
    for name, tp, tag, suf, types in SETS:
        rows = load_jsonl(f"{ROOT}/{tp}")
        recs, cl = claim_cols(f"{ROOT}/output/claims/full_{tag}{suf}.jsonl", types)
        recs2, cl2 = claim_cols(f"{ROOT}/output/claims/full_{tag}{suf}_num2.jsonl", types)
        claims = {"orig": cl}
        if recs2 is not None:
            assert [r["id"] for r in recs2] == [r["id"] for r in recs]
            claims["num2"] = cl2
        ids = [r["id"] for r in recs]
        y = np.array([r["gold"] == "Hallucinated" for r in recs], float)
        scores = {}
        for s in ["base"] + ADAPTERS + ["v6", "v6b", "v8", "reasoned", "reasonedsc"] + ZS:
            p = f"{ROOT}/output/eval_{s}_on_{tag}.json"
            if os.path.exists(p):
                preds = json.load(open(p))["preds"]
                if all(preds[i] is not None for i in ids):
                    scores[s] = np.array([preds[i]["margin"] for i in ids])
        p = f"{ROOT}/output/eval_revise_on_{tag}.json"
        if os.path.exists(p):
            preds = json.load(open(p))["preds"]
            if all(preds[i] is not None for i in ids):
                for f in ("sub", "del", "flip"):
                    scores[f"rev_{f}"] = np.array([preds[i][f] for i in ids], float)
        if all(s in scores for s in ZS):
            scores["direct4"] = np.mean([scores[s] for s in ZS], 0)
        v7 = [f"{ROOT}/output/eval_v7_{z[3:]}_on_{tag}.json" for z in ZS]
        if all(os.path.exists(p) for p in v7):
            preds = [json.load(open(p))["preds"] for p in v7]
            if all(pr[i] is not None for pr in preds for i in ids):
                scores["v7"] = np.mean([[pr[i]["margin"] for i in ids] for pr in preds], 0)
        data[name] = (scores, claims, y)
        groups = E.groups_of(rows, ids); folds = E.fold_of(groups)
        r = {"n": int(len(y)), "alone": {s: float(roc_auc_score(y, v)) for s, v in scores.items()}, "lr": {}, "gb": {}}
        base_lr = None
        for label, need, src in PLAN:
            if not all(s in scores for s in need) or src not in claims:
                continue
            X = np.column_stack([scores[s] for s in need] + [claims[src]])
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
            print(f"  {label:<48} LR AUC {a['auc']:.3f} acc {a['acc']:.3f} ECE {a['ece']:.3f}"
                  + (f"  Δ CI [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "") + f" | GB AUC {g['auc']:.3f} acc {g['acc']:.3f}")
    res["lodo"] = lodo(data)
    print("\n== leave-one-dataset-out (LR fitted on the other two sets)")
    for label in [l for l, _, _ in PLAN]:
        cells = [f"{t} {res['lodo'][t][label]['auc']:.3f}/{res['lodo'][t][label]['acc']:.3f}" for t in res["lodo"] if label in res["lodo"][t]]
        if cells:
            print(f"  {label:<48} " + " | ".join(cells))
    json.dump(res, open(f"{ROOT}/analysis/step1_eval.json", "w"), indent=2)


if __name__ == "__main__":
    main()
