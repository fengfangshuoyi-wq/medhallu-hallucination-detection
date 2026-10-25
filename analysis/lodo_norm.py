"""Exploratory: does label-free per-dataset normalisation of the features fix the LODO calibration shift?
z: subtract each dataset's own feature mean / divide by its sd (uses only that dataset's unlabelled answers)."""
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "analysis"); sys.path.insert(0, "code")
import claims_eval as E
from claims_common import load_jsonl
SC = ["base", "v4", "zs_dq", "zs_dqswap", "zs_qd", "zs_unsup", "reasoned"]
D = {}
for name, tp, tag, suf, types in (("MedHallu", "data_v3/test_v3.jsonl", "test_v3", "", None),
                                  ("CovidQA", "data_halubench/test.jsonl", "halubench", "_focus", ("covidQA",)),
                                  ("PubMedQA", "data_halubench/test.jsonl", "halubench", "_focus", ("pubmedQA",))):
    recs = [r for r in load_jsonl(f"output/claims/full_{tag}{suf}.jsonl") if types is None or r.get("type") in types]
    ids = [r["id"] for r in recs]
    F = np.array([E.claim_features(r) for r in recs])
    m = {k: np.array([json.load(open(f"output/eval_{k}_on_{tag}.json"))["preds"][i]["margin"] for i in ids]) for k in SC}
    m["direct4"] = np.mean([m[k] for k in SC if k.startswith("zs_")], 0)
    m["mean_unsup"] = F[:, E.FEATURES.index("mean_lo_unsup")]; m["worst_num"] = F[:, E.FEATURES.index("max_lo_unsup_reasoned")]
    D[name] = (m, np.array([r["gold"] == "Hallucinated" for r in recs], float))
STACKS = {"core3": ["base"], "core3 + v4": ["base", "v4"], "zero-shot (core3 + direct4 + reasoned)": ["base", "direct4", "reasoned"],
          "core3 + v4 + direct4 + reasoned": ["base", "v4", "direct4", "reasoned"]}
for label, need in STACKS.items():
    cols = need + ["mean_unsup", "worst_num"]
    for mode in ("raw", "z per dataset"):
        X = {}
        for n in D:
            A = np.column_stack([D[n][0][c] for c in cols])
            X[n] = (A - A.mean(0)) / (A.std(0) + 1e-9) if mode != "raw" else A
        cells = []
        for test in D:
            tr = [n for n in D if n != test]
            Xtr, ytr = np.vstack([X[n] for n in tr]), np.concatenate([D[n][1] for n in tr])
            w = np.concatenate([np.full(len(D[n][1]), len(ytr) / 2 / len(D[n][1])) for n in tr])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
            clf = LogisticRegression(C=1.0, max_iter=5000).fit((Xtr - mu) / sd, ytr, sample_weight=w)
            p, y = clf.predict_proba((X[test] - mu) / sd)[:, 1], D[test][1]
            cells.append(f"{test} {roc_auc_score(y, p):.3f}/{((p >= .5) == y).mean():.3f}/ECE {E.ece(p, y):.3f}")
        print(f"{label:<40} {mode:<14} " + " | ".join(cells))
print("hallucination rate:", {n: round(float(D[n][1].mean()), 3) for n in D})

print("\nPrevalence shift: test set subsampled to a lower hallucination rate (20 repeats); z uses the subsample's own stats")
rng = np.random.RandomState(0)
for label in ("core3 + v4", "zero-shot (core3 + direct4 + reasoned)"):
    cols = STACKS[label] + ["mean_unsup", "worst_num"]
    for test in D:
        tr = [n for n in D if n != test]
        for mode in ("raw", "z per dataset"):
            def prep(A):
                return (A - A.mean(0)) / (A.std(0) + 1e-9) if mode != "raw" else A
            Xtr = np.vstack([prep(np.column_stack([D[n][0][c] for c in cols])) for n in tr])
            ytr = np.concatenate([D[n][1] for n in tr])
            w = np.concatenate([np.full(len(D[n][1]), len(ytr) / 2 / len(D[n][1])) for n in tr])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
            clf = LogisticRegression(C=1.0, max_iter=5000).fit((Xtr - mu) / sd, ytr, sample_weight=w)
            A, y = np.column_stack([D[test][0][c] for c in cols]), D[test][1]
            out = []
            for prev in (0.5, 0.3, 0.1):
                acc, fpr, rec = [], [], []
                for _ in range(20):
                    neg, pos = np.where(y == 0)[0], np.where(y == 1)[0]
                    k = int(round(len(neg) * prev / (1 - prev)))
                    idx = np.concatenate([neg, rng.choice(pos, min(k, len(pos)), replace=False)])
                    p = clf.predict_proba((prep(A[idx]) - mu) / sd)[:, 1]; yy = y[idx]
                    acc.append(((p >= .5) == yy).mean()); fpr.append((p[yy == 0] >= .5).mean()); rec.append((p[yy == 1] >= .5).mean())
                out.append(f"prev {prev:.0%}: acc {np.mean(acc):.3f} false-alarm {np.mean(fpr):.3f} recall {np.mean(rec):.3f}")
            print(f"{label:<40} {test:<9} {mode:<14} " + " | ".join(out))
