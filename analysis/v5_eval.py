"""v5 evaluation: does a fine-tuned claim verifier help on data it has not seen?

Verifiers compared (each re-scores the SAME extracted claims):
  zero-shot  untuned Qwen3-8B (Week 9; RAGTruth / HaluBench with evidence focus)
  med64      MED-64: RAGTruth claims only, 5-fold CV ensemble (MedHallu held out)
  v5full     RAGTruth + medical counterfactuals                 (HaluBench held out)
  v5cf       medical counterfactuals only                       (RAGTruth held out)

Per answer and verifier: mean and max log-odds of "unsupported" over its
claims (the agreed definition: unsupported = contradicted + not mentioned).

Calibrators (logistic regression, 5-fold CV grouped by question/document,
out-of-fold predictions only; claims_eval.py):
  core3          base answer score + zero-shot mean + zero-shot reasoned max  (SHAP choice)
  core3+<v>      core3 + the two features of verifier v  (calibrator weighs both views)
  base+<v>       base answer score + verifier v's two features (v replaces zero-shot)
plus <v> raw     mean log-odds of verifier v with no fitting at all.

ΔAUC of core3+<v> over core3 with a paired bootstrap over question groups
(1000 resamples, 95% interval). Each cell is tagged seen / unseen: whether
that dataset contributed training data to verifier v.

Usage: python3 analysis/v5_eval.py      -> analysis/v5_results.json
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

SETS = {"MedHallu": ("data_v3/test_v3.jsonl", "test_v3", ""),
        "RAGTruth": ("data_ragtruth/test_qa.jsonl", "ragtruth", "_focus"),
        "HaluBench": ("data_halubench/test.jsonl", "halubench", "_focus")}
VERIFIERS = {"med64": "output/claims/full_{t}_ft.jsonl",
             "v5full": "output/v5/full_{t}.jsonl",
             "v5cf": "output/v5/cf_{t}.jsonl"}
SEEN = {"med64": {"RAGTruth"}, "v5full": {"RAGTruth", "MedHallu"}, "v5cf": {"MedHallu"}}
SLICES = {"MedHallu": E.SLICES["test_v3"],
          "HaluBench": {"CovidQA (medical)": ("covidQA",), "PubMedQA (medical)": ("pubmedQA",),
                        "DROP": ("DROP",), "FinanceBench": ("FinanceBench",)}}
EPS = 1e-7
B = 1000


def lo_unsup(p_sup):
    p = np.clip(np.asarray(p_sup, float), EPS, 1 - EPS)
    return np.log(1 - p) - np.log(p)


def v_features(rec):
    s = lo_unsup([c["p_ft"][0] for c in rec["claims"]])
    return [s.mean(), s.max()]


def boot_delta(y, a, b, groups, rng):
    """Paired bootstrap over groups: AUC(b) - AUC(a)."""
    ug = np.unique(groups)
    idx_of = {g: np.where(groups == g)[0] for g in ug}
    d = []
    for _ in range(B):
        idx = np.concatenate([idx_of[g] for g in rng.choice(ug, len(ug))])
        if len(set(y[idx])) < 2:
            continue
        d.append(roc_auc_score(y[idx], b[idx]) - roc_auc_score(y[idx], a[idx]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def summary(p, y):
    return {"auc": float(roc_auc_score(y, p)), "acc": float(((p >= 0.5) == y).mean()),
            "ece": float(E.ece(p, y)), "n": int(len(y))}


def evaluate(name, rng):
    tp, tag, suf = SETS[name]
    rows = load_jsonl(f"{ROOT}/{tp}")
    recs = load_jsonl(f"{ROOT}/output/claims/full_{tag}{suf}.jsonl")
    ids = [r["id"] for r in recs]
    y = np.array([r["gold"] == "Hallucinated" for r in recs], float)
    types = np.array([str(r.get("type")) for r in recs])
    base = json.load(open(f"{ROOT}/output/eval_base_on_{tag}.json"))["preds"]
    F = np.array([E.claim_features(r) for r in recs])
    core3 = np.column_stack([[base[i]["margin"] for i in ids],
                             F[:, E.FEATURES.index("mean_lo_unsup")],
                             F[:, E.FEATURES.index("max_lo_unsup_reasoned")]])
    groups = E.groups_of(rows, ids)
    folds = E.fold_of(groups)
    preds = {"core3": E.cv_predict(core3, y, folds)}
    tags = {"core3": "zero-shot"}
    for v, pat in VERIFIERS.items():
        path = f"{ROOT}/{pat.format(t=tag)}"
        if not os.path.exists(path):
            continue
        vr = {r["id"]: r for r in load_jsonl(path)}
        assert all(len(vr[i]["claims"]) == len(r["claims"]) for i, r in zip(ids, recs)), (v, name)
        V = np.array([v_features(vr[i]) for i in ids])
        seen = "seen" if name in SEEN[v] else "UNSEEN"
        preds[f"{v} raw"] = 1 / (1 + np.exp(-V[:, 0]))
        preds[f"base+{v}"] = E.cv_predict(np.column_stack([core3[:, :1], V]), y, folds)
        preds[f"core3+{v}"] = E.cv_predict(np.hstack([core3, V]), y, folds)
        for k in (f"{v} raw", f"base+{v}", f"core3+{v}"):
            tags[k] = seen
    out = {"n": int(len(y)), "pos_rate": float(y.mean()), "overall": {}, "delta_vs_core3": {}, "slices": {}}
    for k, p in preds.items():
        out["overall"][k] = {**summary(p, y), "verifier_saw_dataset": tags[k]}
        if k.startswith("core3+"):
            out["delta_vs_core3"][k] = {"delta_auc": out["overall"][k]["auc"] - out["overall"]["core3"]["auc"],
                                        "ci95": boot_delta(y, preds["core3"], p, groups, rng)}
    for sl, tset in SLICES.get(name, {}).items():
        m = np.isin(types, tset)
        if m.sum() and len(set(y[m])) == 2:
            out["slices"][sl] = {k: summary(p[m], y[m]) for k, p in preds.items()}
    return out


def main():
    rng = np.random.RandomState(42)
    res = {name: evaluate(name, rng) for name in SETS}
    json.dump(res, open(f"{ROOT}/analysis/v5_results.json", "w"), indent=2)
    for name, r in res.items():
        print(f"\n== {name} (n={r['n']}, {r['pos_rate']:.0%} hallucinated)")
        print(f"  {'calibrator':<16}{'AUC':>7}{'acc':>7}{'ECE':>7}  verifier saw this dataset?  ΔAUC vs core3 [95% CI]")
        for k, m in r["overall"].items():
            d = r["delta_vs_core3"].get(k)
            ds = f"{d['delta_auc']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d else ""
            print(f"  {k:<16}{m['auc']:7.3f}{m['acc']:7.3f}{m['ece']:7.3f}  {m['verifier_saw_dataset']:<26}{ds}")
        for sl, block in r["slices"].items():
            print(f"  -- {sl}: " + ", ".join(f"{k} {m['auc']:.3f}" for k, m in block.items()))
    print(f"\nsaved {ROOT}/analysis/v5_results.json")


if __name__ == "__main__":
    main()
