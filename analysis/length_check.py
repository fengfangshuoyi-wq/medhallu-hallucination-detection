"""Does the core-3 calibrator use answer length indirectly?

Answer length was a shortcut in the SHAP control (analysis/FINDINGS_SHAP.md)
and is not a calibrator input. It could still leak in: longer answers have
more claims, and a max over more claims is more likely to be high.

Checks per dataset (same rows and files as analysis/shap_features.py):
  1. Spearman correlation of each core-3 feature with answer length (words).
  2. AUC of the core-3 calibrator (5-fold grouped CV, out-of-fold) WITHIN
     answer-length quartiles, next to the AUC of length alone in that quartile.
     If core-3 stays high inside every quartile while length is near 0.5
     there, the calibrator ranks answers by evidence, not by length.
  3. Same with length regressed out of the out-of-fold score (residual AUC).

Output: analysis/length_check.json
"""
import json, os, sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import claims_eval as E
from claims_common import load_jsonl, parse
from paths import ROOT

SETS = {"MedHallu": ("data_v3/test_v3.jsonl", "test_v3", ""),
        "RAGTruth": ("data_ragtruth/test_qa.jsonl", "ragtruth", "_focus"),
        "HaluBench": ("data_halubench/test.jsonl", "halubench", "_focus")}
NAMES = ["base_margin", "mean_lo_unsup", "max_lo_unsup_reasoned"]


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def main():
    out = {}
    for name, (tp, tag, suf) in SETS.items():
        rows = load_jsonl(f"{ROOT}/{tp}")
        recs = load_jsonl(f"{ROOT}/output/claims/full_{tag}{suf}.jsonl")
        ids = [r["id"] for r in recs]
        y = np.array([r["gold"] == "Hallucinated" for r in recs], int)
        base = json.load(open(f"{ROOT}/output/eval_base_on_{tag}.json"))["preds"]
        F = np.array([E.claim_features(r) for r in recs])
        X = np.column_stack([[base[i]["margin"] for i in ids], F[:, E.FEATURES.index("mean_lo_unsup")],
                             F[:, E.FEATURES.index("max_lo_unsup_reasoned")]])
        L = np.array([len(parse(rows[i]["prompt"])[2].split()) for i in ids], float)
        p = E.cv_predict(X, y.astype(float), E.fold_of(E.groups_of(rows, ids)))
        res = {"n": len(y), "auc_core3": auc(y, p), "auc_length_alone": auc(y, L),
               "spearman_with_length": {n: float(spearmanr(X[:, j], L).correlation) for j, n in enumerate(NAMES)},
               "spearman_score_with_length": float(spearmanr(p, L).correlation), "quartiles": []}
        edges = np.unique(np.quantile(L, [0, .25, .5, .75, 1]))   # short answers can tie quartile edges
        for q in range(len(edges) - 1):
            m = (L >= edges[q]) & ((L < edges[q + 1]) if q < len(edges) - 2 else (L <= edges[q + 1]))
            res["quartiles"].append({"words": [float(edges[q]), float(edges[q + 1])], "n": int(m.sum()),
                                     "pos_rate": float(y[m].mean()), "auc_core3": auc(y[m], p[m]),
                                     "auc_length": auc(y[m], L[m])})
        # residual: remove the linear effect of log length from the logit of the score
        lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
        A = np.column_stack([np.ones_like(L), np.log1p(L)])
        resid = lg - A @ np.linalg.lstsq(A, lg, rcond=None)[0]
        res["auc_core3_length_residualised"] = auc(y, resid)
        out[name] = res
        print(f"\n== {name}: core3 AUC {res['auc_core3']:.3f} | length alone {res['auc_length_alone']:.3f} | "
              f"core3 with length regressed out {res['auc_core3_length_residualised']:.3f}")
        print("   Spearman with length: " + ", ".join(f"{k} {v:+.2f}" for k, v in res["spearman_with_length"].items())
              + f", calibrated score {res['spearman_score_with_length']:+.2f}")
        for qd in res["quartiles"]:
            print(f"   length {qd['words'][0]:.0f}-{qd['words'][1]:.0f} words (n={qd['n']}, {qd['pos_rate']:.0%} halluc.): "
                  f"core3 AUC {qd['auc_core3']:.3f}, length AUC {qd['auc_length']:.3f}")
    json.dump(out, open(f"{ROOT}/analysis/length_check.json", "w"), indent=2)


if __name__ == "__main__":
    main()
