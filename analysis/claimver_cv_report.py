"""5-fold CV report for the fine-tuned claim verifier on RAGTruth train.

Reads output/claimver/fold{k}_val.jsonl (each fold scored by the adapter that
did NOT train on it) and compares with the zero-shot verifier on the same
claims. Claim-level AUC for "not supported" (B or C vs A), per fold and
mean +- sd, plus answer-level AUC (least-supported claim decides).
"""
import json, os, sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from claims_eval import auc
from claims_common import load_jsonl
from paths import ROOT


def main():
    res = defaultdict(list)
    for k in range(5):
        p = f"{ROOT}/output/claimver/fold{k}_val.jsonl"
        if not os.path.exists(p):
            continue
        rows = load_jsonl(p)
        y = np.array([r["completion"] != "A" for r in rows], float)
        zs = np.array([1 - r["zs"][0] for r in rows]); ft = np.array([1 - r["ft"][0] for r in rows])
        res["claim_zs"].append(auc(zs, y)); res["claim_ft"].append(auc(ft, y))
        ans = defaultdict(lambda: [0.0, 0.0, 0.0])
        for r, a, b in zip(rows, zs, ft):
            s = ans[r["answer_id"]]
            s[0] = max(s[0], a); s[1] = max(s[1], b); s[2] = max(s[2], r["completion"] != "A")
        A = np.array(list(ans.values()))
        res["answer_zs"].append(auc(A[:, 0], A[:, 2])); res["answer_ft"].append(auc(A[:, 1], A[:, 2]))
        print(f"fold{k}: claims {len(rows)}  claim AUC zs {res['claim_zs'][-1]:.3f} ft {res['claim_ft'][-1]:.3f}"
              f"  | answer AUC zs {res['answer_zs'][-1]:.3f} ft {res['answer_ft'][-1]:.3f}")
    for key, v in res.items():
        print(f"  {key:<10} {np.mean(v):.3f} +- {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}  (n_folds={len(v)})")


if __name__ == "__main__":
    main()
