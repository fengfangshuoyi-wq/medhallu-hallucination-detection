"""Confirmation on the untouched HaluBench holdout (data_halubench/holdout.jsonl: CovidQA 250 + 250,
PubMedQA 135 hallucinated + 131 correct; no analysis looked at these rows before this script).

Written and committed BEFORE the holdout scores existed (2026-10-25 ~14:15). Configurations
(fixed here, nothing else is reported as a result of the holdout):
  core3                 untuned answer-level margin + mean unsupported claim + worst numeric claim
  core3 + v4            previous best (fine-tuned answer-level judge, Week 8)
  core3 + v6            answer-level counterfactuals
  core3 + v6b           v6 with supported additions as controls   <- primary
  zero-shot             core3 + direct4 + reasoned (no fine-tuning)
Primary comparisons: core3 + v6b vs core3 + v4 and vs core3, on holdout PubMedQA and CovidQA.
Added 14:17 (commit c9028a8), still before any holdout score existed: core3 + v8 (v6b + swap edits and
style-matched additions, designed from the HaluBench TEST errors; job v8), compared with
core3 + v6b. Reported only if its scores exist.

Protocols:
  transfer  LR calibrator fitted on the three existing medical test sets (MedHallu test_v3,
            HaluBench CovidQA / PubMedQA test; equal weight per set) and applied to the holdout
            without any holdout label -- the deployment situation.
  in-set    5-fold grouped CV inside each holdout subset (as the per-set CV elsewhere).
Paired bootstrap over question groups for ΔAUC (transfer predictions). -> analysis/holdout_eval.json
"""
import json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import claims_eval as E
from claims_common import load_jsonl
from paths import ROOT
from v5_eval import boot_delta

TRAIN = (("MedHallu", "data_v3/test_v3.jsonl", "test_v3", "", None),
         ("CovidQA", "data_halubench/test.jsonl", "halubench", "_focus", ("covidQA",)),
         ("PubMedQA", "data_halubench/test.jsonl", "halubench", "_focus", ("pubmedQA",)))
HOLDOUT = (("CovidQA holdout", "data_halubench/holdout.jsonl", "holdout", "_focus", ("covidQA",)),
           ("PubMedQA holdout", "data_halubench/holdout.jsonl", "holdout", "_focus", ("pubmedQA",)))
ZS = ["zs_dq", "zs_dqswap", "zs_qd", "zs_unsup"]
CONFIGS = [("core3", ["base"]), ("core3 + v4", ["base", "v4"]), ("core3 + v6", ["base", "v6"]),
           ("core3 + v6b", ["base", "v6b"]), ("zero-shot", ["base", "direct4", "reasoned"]),
           ("core3 + v8", ["base", "v8"])]


def load(tp, tag, suf, types):
    rows = load_jsonl(f"{ROOT}/{tp}")
    recs = [r for r in load_jsonl(f"{ROOT}/output/claims/full_{tag}{suf}.jsonl") if types is None or r.get("type") in types]
    ids = [r["id"] for r in recs]
    F = np.array([E.claim_features(r) for r in recs])
    m = {"mean_unsup": F[:, E.FEATURES.index("mean_lo_unsup")], "worst_num": F[:, E.FEATURES.index("max_lo_unsup_reasoned")]}
    for s in ["base", "v4", "v6", "v6b", "v8", "reasoned"] + ZS:
        path = f"{ROOT}/output/eval_{s}_on_{tag}.json"
        if s == "v8" and not os.path.exists(path):
            continue
        preds = json.load(open(path))["preds"]
        m[s] = np.array([preds[i]["margin"] for i in ids])
    m["direct4"] = np.mean([m[s] for s in ZS], 0)
    y = np.array([r["gold"] == "Hallucinated" for r in recs], float)
    return m, y, E.groups_of(rows, ids)


def summary(p, y):
    return {"auc": float(roc_auc_score(y, p)), "acc": float(((p >= .5) == y).mean()), "ece": float(E.ece(p, y)),
            "false_alarm": float((p[y == 0] >= .5).mean()), "recall": float((p[y == 1] >= .5).mean())}


def main():
    tr = {n: load(*a) for n, *a in TRAIN}
    ho = {n: load(*a) for n, *a in HOLDOUT}
    res = {}
    for name, (m, y, g) in ho.items():
        res[name] = {"n": int(len(y)), "pos_rate": float(y.mean()), "transfer": {}, "in_set": {}}
        preds = {}
        for label, need in CONFIGS:
            if not all(c in m and all(c in tr[n][0] for n in tr) for c in need):
                continue
            cols = need + ["mean_unsup", "worst_num"]
            X = lambda d: np.column_stack([d[c] for c in cols])
            Xtr = np.vstack([X(tr[n][0]) for n in tr]); ytr = np.concatenate([tr[n][1] for n in tr])
            w = np.concatenate([np.full(len(tr[n][1]), len(ytr) / len(tr) / len(tr[n][1])) for n in tr])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
            clf = LogisticRegression(C=1.0, max_iter=5000).fit((Xtr - mu) / sd, ytr, sample_weight=w)
            preds[label] = clf.predict_proba((X(m) - mu) / sd)[:, 1]
            res[name]["transfer"][label] = summary(preds[label], y)
            res[name]["in_set"][label] = summary(E.cv_predict(X(m), y, E.fold_of(g)), y)
        for a, b in (("core3", "core3 + v6b"), ("core3 + v4", "core3 + v6b"), ("core3", "core3 + v6"),
                     ("core3", "zero-shot"), ("core3", "core3 + v4"), ("core3 + v6b", "core3 + v8")):
            if a in preds and b in preds:
                # fresh seed per comparison: each CI is the same whichever other configurations exist
                res[name]["transfer"][b][f"delta_ci_vs_{a}"] = boot_delta(y.astype(int), preds[a], preds[b], g,
                                                                          np.random.RandomState(11))
        res[name]["alone"] = {s: float(roc_auc_score(y, m[s])) for s in ("base", "v4", "v6", "v6b", "v8", "direct4", "reasoned") if s in m}
        print(f"\n== {name} (n={len(y)}, {y.mean():.0%} hallucinated) alone: "
              + ", ".join(f"{k} {v:.3f}" for k, v in res[name]["alone"].items()))
        for label in res[name]["transfer"]:
            t, c = res[name]["transfer"][label], res[name]["in_set"][label]
            cis = " ".join(f"Δvs[{k[12:]}] [{v[0]:+.3f},{v[1]:+.3f}]" for k, v in t.items() if k.startswith("delta_ci_vs_"))
            print(f"  {label:<12} transfer AUC {t['auc']:.3f} acc {t['acc']:.3f} ECE {t['ece']:.3f} "
                  f"(false alarms {t['false_alarm']:.2f}, recall {t['recall']:.2f}) | in-set CV AUC {c['auc']:.3f} acc {c['acc']:.3f}  {cis}")
    json.dump(res, open(f"{ROOT}/analysis/holdout_eval.json", "w"), indent=2)


if __name__ == "__main__":
    main()
