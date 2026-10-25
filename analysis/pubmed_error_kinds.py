"""How often is the least-supported claim of a flagged correct answer hedged speculation (may/suggest/potential)?"""
import json, sys, re
import numpy as np
sys.path.insert(0, "analysis"); sys.path.insert(0, "code")
import claims_eval as E
from claims_common import load_jsonl
HEDGE = re.compile(r"\b(may|might|could|suggests?|suggested|potential(ly)?|possibl[ey]|likely|appears?|seems?|warrant|should|need(s|ed)? to|further)\b", re.I)
ADA = ["v1", "v2", "v3", "v3full", "v4", "v4rt"]
rows = load_jsonl("data_halubench/test.jsonl")
for sub in ("pubmedQA", "covidQA"):
    recs = [r for r in load_jsonl("output/claims/full_halubench_focus.jsonl") if r.get("type") == sub]
    ids = [r["id"] for r in recs]
    y = np.array([r["gold"] == "Hallucinated" for r in recs], float)
    F = np.array([E.claim_features(r) for r in recs])
    cl = np.column_stack([F[:, E.FEATURES.index("mean_lo_unsup")], F[:, E.FEATURES.index("max_lo_unsup_reasoned")]])
    m = {k: np.array([json.load(open(f"output/eval_{k}_on_halubench.json"))["preds"][i]["margin"] for i in ids]) for k in ["base"] + ADA}
    p = E.cv_predict(np.column_stack([m["base"], m["v4"], cl]), y, E.fold_of(E.groups_of(rows, ids)))
    def hedged_worst(r):
        w = min(r["claims"], key=lambda c: E.view(c, "mean")[0])
        return bool(w.get("hedged")) or bool(HEDGE.search(w["claim"])), E.view(w, "mean")[0]
    H = np.array([hedged_worst(r)[0] for r in recs]); S = np.array([hedged_worst(r)[1] for r in recs])
    groups = {"FP (correct, flagged)": (y == 0) & (p >= .5), "TN (correct, passed)": (y == 0) & (p < .5),
              "TP (halluc., caught)": (y == 1) & (p >= .5), "FN (halluc., missed)": (y == 1) & (p < .5)}
    print(f"\n{sub}:")
    for g, mask in groups.items():
        print(f"  {g:<24} n={mask.sum():3d}  worst claim hedged {H[mask].mean():.0%}  worst claim rejected (p_sup<0.1) {(S[mask] < .1).mean():.0%}")
