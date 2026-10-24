"""Optimising step 1 (answer-level judgment) with a fine-tuned model. Medical data only.
(1) combos of base / v4 answer-level scores with the claim features (and v5full);
(2) CovidQA shortcut check: AUC inside copied / not-copied answers."""
import json, re, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "analysis"); sys.path.insert(0, "code")
import claims_eval as E
from claims_common import load_jsonl, parse
from v5_eval import boot_delta
rng = np.random.RandomState(7)
lo = lambda p: np.log(1 - np.clip(p, 1e-7, 1 - 1e-7)) - np.log(np.clip(p, 1e-7, 1 - 1e-7))
norm = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
out = {}
for name, tp, tag, suf, types in (("MedHallu", "data_v3/test_v3.jsonl", "test_v3", "", None),
                                  ("CovidQA", "data_halubench/test.jsonl", "halubench", "_focus", ("covidQA",)),
                                  ("PubMedQA", "data_halubench/test.jsonl", "halubench", "_focus", ("pubmedQA",))):
    rows = load_jsonl(tp)
    recs = [r for r in load_jsonl(f"output/claims/full_{tag}{suf}.jsonl") if types is None or r.get("type") in types]
    ids = [r["id"] for r in recs]
    y = np.array([r["gold"] == "Hallucinated" for r in recs], float)
    F = np.array([E.claim_features(r) for r in recs])
    cl = np.column_stack([F[:, E.FEATURES.index("mean_lo_unsup")], F[:, E.FEATURES.index("max_lo_unsup_reasoned")]])
    m = {k: np.array([json.load(open(f"output/eval_{k}_on_{tag}.json"))["preds"][i]["margin"] for i in ids]) for k in ("base", "v4")}
    v5r = {json.loads(l)["id"]: json.loads(l) for l in open(f"output/v5/full_{tag}.jsonl")}
    V5 = np.array([[lo(np.array([c["p_ft"][0] for c in v5r[i]["claims"]])).mean(), lo(np.array([c["p_ft"][0] for c in v5r[i]["claims"]])).max()] for i in ids])
    groups = E.groups_of(rows, ids); folds = E.fold_of(groups)
    cv = lambda X: E.cv_predict(X, y, folds)
    P = {"core3 (base)": cv(np.column_stack([m["base"], cl])),
         "core3 with v4": cv(np.column_stack([m["v4"], cl])),
         "core3 + v4": cv(np.column_stack([m["base"], m["v4"], cl])),
         "core3 + v4 + v5full": cv(np.column_stack([m["base"], m["v4"], cl, V5]))}
    res = {k: {"auc": float(roc_auc_score(y, p)), "acc": float(((p >= .5) == y).mean()), "ece": float(E.ece(p, y))} for k, p in P.items()}
    for k in list(P)[1:]:
        res[k]["delta_ci"] = boot_delta(y.astype(int), P["core3 (base)"], P[k], groups, rng)
    if name == "CovidQA":
        copied = np.array([norm(parse(rows[i]["prompt"])[2]) in norm(parse(rows[i]["prompt"])[1]) for i in ids])
        res["copy_check"] = {"copied_share_correct": float(copied[y == 0].mean()), "copied_share_halluc": float(copied[y == 1].mean()),
                             "auc_copy_rule": float(roc_auc_score(y, ~copied))}
        for g, mask in (("not copied", ~copied), ("copied", copied)):
            if len(set(y[mask])) == 2:
                res["copy_check"][g] = {"n": int(mask.sum()), "halluc": int(y[mask].sum()),
                                        **{k: float(roc_auc_score(y[mask], P[k][mask])) for k in P},
                                        "base alone": float(roc_auc_score(y[mask], m["base"][mask])),
                                        "v4 alone": float(roc_auc_score(y[mask], m["v4"][mask]))}
    out[name] = res
    print(f"\n== {name} (n={len(y)})")
    for k, v in res.items():
        print(f"  {k:<22} {json.dumps(v)}")
json.dump(out, open("analysis/step1_ft.json", "w"), indent=2)
