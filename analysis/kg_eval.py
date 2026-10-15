"""Does the knowledge-graph signal add to the core-3 calibrator?

Feature sets per answer (imputed with the dataset median when an answer has no
usable triple; a flag carries that information):
  kg1         version 1 (code/kg_build.py): SapBERT match to the closest edge
              -> 1-sim mean/max, max P(contradiction), mean 1-P(entailment)
  kg2_edges   version 2 (code/kg_build2.py): no aim/hypothesis edges, whole-
              triple sentence encoder -> 1-sim mean, max P(con), mean 1-P(ent)
  kg2_sents   version 2, answer triple vs its top-3 evidence sentences ->
              mean over triples of 1 - max P(ent), max P(con), worst triple's
              max P(ent)
  kg2_all     kg2_edges + kg2_sents

Calibrators (logistic regression, 5-fold grouped CV, out-of-fold): core3,
each set alone, core3 + each set; ΔAUC over core3 with a paired bootstrap over
question groups. Also on the subset of answers that have usable triples (refit
on the subset), where the graph can speak at all.

Output: analysis/kg_results.json
"""
import json, os, sys

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import claims_eval as E
from claims_common import load_jsonl
from paths import ROOT
from v5_eval import SETS, SLICES, boot_delta, summary


def impute(X):
    X = np.array(X, float)
    for j in range(X.shape[1]):
        m = np.isnan(X[:, j])
        if m.any():
            X[m, j] = np.nanmedian(X[:, j]) if (~m).any() else 0.0
    return X


def kg1(rec):
    ts = [t for t in rec["triples"] if t.get("p")]
    if not ts:
        return [np.nan] * 4
    sim = np.array([t["best_sim"] for t in ts]); p = np.array([t["p"] for t in ts])
    return [(1 - sim).mean(), (1 - sim).max(), p[:, 2].max(), (1 - p[:, 0]).mean()]


def kg2_edges(rec):
    ts = [t for t in rec["triples"] if t.get("edge_p")]
    if not ts:
        return [np.nan] * 3
    sim = np.array([t["edge_sim"] for t in ts]); p = np.array([t["edge_p"] for t in ts])
    return [(1 - sim).mean(), p[:, 2].max(), (1 - p[:, 0]).mean()]


def kg2_sents(rec):
    ts = [t for t in rec["triples"] if t.get("sent_p")]
    if not ts:
        return [np.nan] * 3
    best_ent = np.array([max(q[0] for q in t["sent_p"]) for t in ts])
    max_con = max(q[2] for t in ts for q in t["sent_p"])
    return [(1 - best_ent).mean(), max_con, best_ent.min()]


def evaluate(name, rng):
    tp, tag, suf = SETS[name]
    p1, p2 = f"{ROOT}/output/kg/{tag}_match.jsonl", f"{ROOT}/output/kg/{tag}_match2.jsonl"
    if not os.path.exists(p1):
        return None
    rows = load_jsonl(f"{ROOT}/{tp}")
    recs = load_jsonl(f"{ROOT}/output/claims/full_{tag}{suf}.jsonl")
    ids = [r["id"] for r in recs]
    y = np.array([r["gold"] == "Hallucinated" for r in recs], int)
    base = json.load(open(f"{ROOT}/output/eval_base_on_{tag}.json"))["preds"]
    F = np.array([E.claim_features(r) for r in recs])
    core3 = np.column_stack([[base[i]["margin"] for i in ids], F[:, E.FEATURES.index("mean_lo_unsup")],
                             F[:, E.FEATURES.index("max_lo_unsup_reasoned")]])
    m1 = {r["row"]: r for r in load_jsonl(p1)}
    sets = {"kg1": [kg1(m1[i]) for i in ids]}
    has = np.array([any(t.get("p") for t in m1[i]["triples"]) for i in ids])
    if os.path.exists(p2):
        m2 = {r["row"]: r for r in load_jsonl(p2)}
        sets["kg2_edges"] = [kg2_edges(m2[i]) for i in ids]
        sets["kg2_sents"] = [kg2_sents(m2[i]) for i in ids]
        sets["kg2_all"] = [a + b for a, b in zip(sets["kg2_edges"], sets["kg2_sents"])]
    flag = (~has).astype(float)[:, None]
    X = {k: np.hstack([impute(v), flag]) for k, v in sets.items()}
    groups = E.groups_of(rows, ids)
    folds = E.fold_of(groups)
    yf = y.astype(float)
    preds = {"core3": E.cv_predict(core3, yf, folds)}
    for k, v in X.items():
        preds[k] = E.cv_predict(v, yf, folds)
        preds[f"core3+{k}"] = E.cv_predict(np.hstack([core3, v]), yf, folds)
    out = {"n": int(len(y)), "pos_rate": float(y.mean()), "answers_with_triples": float(has.mean()),
           "overall": {k: summary(p, y) for k, p in preds.items()}, "delta": {}, "subset_with_triples": {},
           "slices": {}}
    for k in X:
        out["delta"][f"core3+{k}"] = {
            "delta_auc": out["overall"][f"core3+{k}"]["auc"] - out["overall"]["core3"]["auc"],
            "ci95": boot_delta(y, preds["core3"], preds[f"core3+{k}"], groups, rng)}
    # subset where the graph can speak: refit on answers with usable triples
    if has.sum() > 50 and len(set(y[has])) == 2:
        fs = E.fold_of(groups[has])
        sub = {"core3": E.cv_predict(core3[has], yf[has], fs)}
        for k in X:
            sub[f"core3+{k}"] = E.cv_predict(np.hstack([core3[has], X[k][has][:, :-1]]), yf[has], fs)
        out["subset_with_triples"] = {"n": int(has.sum()), **{k: summary(p, y[has]) for k, p in sub.items()}}
        best = max((k for k in sub if k != "core3"), key=lambda k: out["subset_with_triples"][k]["auc"])
        out["subset_with_triples"]["best_delta"] = {
            "set": best, "delta_auc": out["subset_with_triples"][best]["auc"] - out["subset_with_triples"]["core3"]["auc"],
            "ci95": boot_delta(y[has], sub["core3"], sub[best], groups[has], rng)}
    types = np.array([str(r.get("type")) for r in recs])
    for sl, tset in SLICES.get(name, {}).items():
        m = np.isin(types, tset)
        if m.sum() and len(set(y[m])) == 2:
            out["slices"][sl] = {k: summary(p[m], y[m]) for k, p in preds.items() if k.startswith("core3")}
    return out


def main():
    rng = np.random.RandomState(42)
    res = {}
    for name in SETS:
        r = evaluate(name, rng)
        if r is None:
            print(f"{name}: no KG output yet")
            continue
        res[name] = r
        print(f"\n== {name} (n={r['n']}; answers with usable triples {r['answers_with_triples']:.0%})")
        for k, m in r["overall"].items():
            d = r["delta"].get(k)
            ds = f"   Δ {d['delta_auc']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d else ""
            print(f"  {k:<16} AUC {m['auc']:.3f}  acc {m['acc']:.3f}{ds}")
        s = r["subset_with_triples"]
        if s:
            print(f"  subset with triples (n={s['n']}): " + ", ".join(
                f"{k} {v['auc']:.3f}" for k, v in s.items() if isinstance(v, dict) and "auc" in v)
                  + f" | best Δ {s['best_delta']['set']} {s['best_delta']['delta_auc']:+.3f} "
                    f"[{s['best_delta']['ci95'][0]:+.3f}, {s['best_delta']['ci95'][1]:+.3f}]")
        for sl, block in r["slices"].items():
            print(f"  -- {sl}: " + ", ".join(f"{k} {m['auc']:.3f}" for k, m in block.items()))
    json.dump(res, open(f"{ROOT}/analysis/kg_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
