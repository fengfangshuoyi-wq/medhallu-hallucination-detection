"""Final Week 9 comparison table, all variants on all three test sets.

  claims    zero-shot claim-level score (least-supported claim, log-odds)
  nopilot   same, excluding the ~200 pilot rows per set used for design decisions
  fused     z(claims) + z(base answer-level score): two zero-shot signals, no labels
  cv        5-fold grouped CV calibration of claim features + base score (uses labels)
Answer-level rows (base, v1, v3, v4) are the earlier single-pass classifiers.
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import claims_eval as E
from claims_common import load_jsonl
from paths import ROOT

SETS = {"MedHallu": ("data_v3/test_v3.jsonl", "test_v3"),
        "RAGTruth": ("data_ragtruth/test_qa.jsonl", "ragtruth"),
        "HaluBench": ("data_halubench/test.jsonl", "halubench")}
VARIANTS = [("claims, no focus", "", False), ("claims + focus", "_focus", False),
            ("claims, fine-tuned verifier", "_ft", True)]


def z(v):
    return (v - v.mean()) / v.std()


def margins(tag, model, ids):
    p = f"{ROOT}/output/eval_{model}_on_{tag}.json"
    pr = json.load(open(p))["preds"]
    return np.array([pr[i]["margin"] for i in ids])


def main():
    zi = E.FEATURES.index("max_lo_unsup")
    table = {}
    for name, (tp, tag) in SETS.items():
        rows = load_jsonl(f"{ROOT}/{tp}")
        pilot = {r["id"] for r in load_jsonl(f"{ROOT}/output/claims/pilot2_{tag}.jsonl")}
        out = []
        for label, suffix, ft in VARIANTS:
            f = f"{ROOT}/output/claims/full_{tag}{suffix}.jsonl"
            if not os.path.exists(f):
                continue
            E.USE_FT = ft
            R = load_jsonl(f)
            ids = [r["id"] for r in R]
            y = np.array([r["gold"] == "Hallucinated" for r in R], float)
            X = np.array([E.claim_features(r) for r in R])
            c, b = X[:, zi], margins(tag, "base", ids)
            keep = np.array([i not in pilot for i in ids])
            fz = z(c) + z(b)
            cv = E.cv_predict(np.hstack([X, b[:, None]]), y, E.fold_of(E.groups_of(rows, ids)))
            out.append([label, E.auc(c, y), E.auc(c[keep], y[keep]), E.auc(fz, y),
                        E.auc(fz[keep], y[keep]), E.auc(cv, y), E.ece(cv, y)])
        E.USE_FT = False
        ids = list(range(len(rows)))
        y = np.array([r["completion"] == "Hallucinated" for r in rows], float)
        for m in ("base", "v1", "v3", "v4"):
            if os.path.exists(f"{ROOT}/output/eval_{m}_on_{tag}.json"):
                out.append([f"answer-level {m}", E.auc(margins(tag, m, ids), y)] + [None] * 5)
        table[name] = out
    hdr = ["method", "claims", "nopilot", "fused", "nopilot", "cv", "cv ECE"]
    for name, L in table.items():
        print(f"\n== {name}")
        print("  " + hdr[0].ljust(30) + "".join(h.rjust(9) for h in hdr[1:]))
        for label, *m in L:
            print("  " + label.ljust(30) + "".join(f"{x:9.3f}" if x is not None else "        -" for x in m))
    json.dump(table, open(f"{ROOT}/analysis/claims_final_table.json", "w"), indent=2)


if __name__ == "__main__":
    main()
