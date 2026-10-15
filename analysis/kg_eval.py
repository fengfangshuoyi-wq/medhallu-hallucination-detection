"""Does the knowledge-graph signal (code/kg_build.py) add to the core-3 calibrator?

Per answer, from output/kg/<tag>_match.jsonl (answer triples that their answer
entails, each matched to the closest evidence edge of its question):
  kg_unmatched_mean / max   1 - SapBERT similarity to the closest edge
                            (high: the graph has nothing like it -> "not mentioned")
  kg_contra_max             max NLI P(contradiction) of closest edge -> answer triple
  kg_unsup_mean             mean 1 - NLI P(entailment) of closest edge -> answer triple
  kg_no_triples             no usable answer triple (features then set to the
                            dataset median and this flag carries the information)

Calibrators (logistic regression, 5-fold grouped CV, out-of-fold):
  core3, kg (the five features), core3+kg; plus each feature alone without fitting.
ΔAUC of core3+kg over core3 with a paired bootstrap over question groups.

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

KG = ["kg_unmatched_mean", "kg_unmatched_max", "kg_contra_max", "kg_unsup_mean", "kg_no_triples"]


def kg_features(rec):
    ts = [t for t in rec["triples"] if t.get("p")]
    if not ts:
        return [np.nan, np.nan, np.nan, np.nan, 1.0]
    sim = np.array([t["best_sim"] for t in ts])
    p = np.array([t["p"] for t in ts])
    return [float((1 - sim).mean()), float((1 - sim).max()), float(p[:, 2].max()), float((1 - p[:, 0]).mean()), 0.0]


def evaluate(name, rng):
    tp, tag, suf = SETS[name]
    path = f"{ROOT}/output/kg/{tag}_match.jsonl"
    if not os.path.exists(path):
        return None
    rows = load_jsonl(f"{ROOT}/{tp}")
    recs = load_jsonl(f"{ROOT}/output/claims/full_{tag}{suf}.jsonl")
    ids = [r["id"] for r in recs]
    y = np.array([r["gold"] == "Hallucinated" for r in recs], int)
    base = json.load(open(f"{ROOT}/output/eval_base_on_{tag}.json"))["preds"]
    F = np.array([E.claim_features(r) for r in recs])
    core3 = np.column_stack([[base[i]["margin"] for i in ids], F[:, E.FEATURES.index("mean_lo_unsup")],
                             F[:, E.FEATURES.index("max_lo_unsup_reasoned")]])
    kgr = {r["row"]: r for r in load_jsonl(path)}
    K = np.array([kg_features(kgr[i]) for i in ids], float)
    for j in range(4):
        K[np.isnan(K[:, j]), j] = np.nanmedian(K[:, j])
    groups = E.groups_of(rows, ids)
    folds = E.fold_of(groups)
    preds = {"core3": E.cv_predict(core3, y.astype(float), folds),
             "kg": E.cv_predict(K, y.astype(float), folds),
             "core3+kg": E.cv_predict(np.hstack([core3, K]), y.astype(float), folds)}
    out = {"n": int(len(y)), "pos_rate": float(y.mean()),
           "answers_without_triples": float(K[:, 4].mean()),
           "raw_feature_auc": {k: float(roc_auc_score(y, K[:, j])) for j, k in enumerate(KG[:4])},
           "overall": {k: summary(p, y) for k, p in preds.items()},
           "delta_core3+kg": {"delta_auc": float(roc_auc_score(y, preds["core3+kg"]) - roc_auc_score(y, preds["core3"])),
                              "ci95": boot_delta(y, preds["core3"], preds["core3+kg"], groups, rng)},
           "slices": {}}
    types = np.array([str(r.get("type")) for r in recs])
    for sl, tset in SLICES.get(name, {}).items():
        m = np.isin(types, tset)
        if m.sum() and len(set(y[m])) == 2:
            out["slices"][sl] = {k: summary(p[m], y[m]) for k, p in preds.items()}
    # extraction / filter statistics
    tri = load_jsonl(f"{ROOT}/output/kg/{tag}_triples.jsonl")
    allt = [t for u in tri for t in u["triples"]]
    # the triples file is written before the NLI filter; entailment counts are in the job log
    out["extraction"] = {"units": len(tri), "units_without_triples": float(np.mean([not u["triples"] for u in tri])),
                         "triples": len(allt),
                         "answer_triples_kept": int(sum(r["n_kept"] for r in kgr.values())),
                         "answer_triples_extracted": int(sum(r["n_answer_triples"] for r in kgr.values()))}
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
        d = r["delta_core3+kg"]
        print(f"\n== {name} (n={r['n']}): answers without usable triples {r['answers_without_triples']:.1%}; "
              f"extraction {json.dumps(r['extraction'])}")
        print("  raw KG feature AUC: " + ", ".join(f"{k} {v:.3f}" for k, v in r["raw_feature_auc"].items()))
        for k, m in r["overall"].items():
            print(f"  {k:<10} AUC {m['auc']:.3f}  acc {m['acc']:.3f}  ECE {m['ece']:.3f}")
        print(f"  ΔAUC core3+kg vs core3: {d['delta_auc']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
        for sl, block in r["slices"].items():
            print(f"  -- {sl}: " + ", ".join(f"{k} {m['auc']:.3f}" for k, m in block.items()))
    old = json.load(open(f"{ROOT}/analysis/kg_results.json")) if os.path.exists(f"{ROOT}/analysis/kg_results.json") else {}
    json.dump({**old, **res}, open(f"{ROOT}/analysis/kg_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
