"""Accuracy of each answer-level judge version (exploratory; for the Week 11 slides, where
accuracy shows the change between versions more plainly than AUC; the AUCs are in
step1_eval.json and holdout_eval.json).

Judge alone, per medical test set:
  own  -- the judge's own verdict, margin > 0 (no calibrator; v7 = mean of its four prompts);
  lodo -- LR on the margin fitted on the other two sets, equal weight per set (step1_eval.lodo);
  cv   -- LR on the margin, 5-fold grouped CV within the set (as step1_eval).
core3 + judge under LODO is recomputed with step1_eval.lodo and checked against step1_eval.json.
Answer-only probe accuracy (threshold 0.5; 0.5 = no shortcut) on each version's new training
pairs, rebuilt as code/v6_answer_cf.py build does; its AUC is checked against analysis/<tag>_cf.json.
-> analysis/version_accuracy.json
"""
import json, os, random, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import claims_eval as E
from claims_common import load_jsonl
from paths import ROOT
from prepare_data import build_prompt
import step1_eval as S
import v6_answer_cf as CF

JUDGES = ["base", "v4", "v6", "v6b", "v7", "v8"]


def acc(p, y, t=.5):
    return float(((p >= t) == y).mean())


def load_sets():
    data, folds = {}, {}
    for name, tp, tag, suf, types in S.SETS:
        recs, cl = S.claim_cols(f"{ROOT}/output/claims/full_{tag}{suf}.jsonl", types)
        ids = [r["id"] for r in recs]
        y = np.array([r["gold"] == "Hallucinated" for r in recs], float)
        scores = {}
        for s in ["base", "v4", "v6", "v6b", "v8"]:
            preds = json.load(open(f"{ROOT}/output/eval_{s}_on_{tag}.json"))["preds"]
            scores[s] = np.array([preds[i]["margin"] for i in ids])
        preds = [json.load(open(f"{ROOT}/output/eval_v7_{z[3:]}_on_{tag}.json"))["preds"] for z in S.ZS]
        scores["v7"] = np.mean([[pr[i]["margin"] for i in ids] for pr in preds], 0)
        data[name] = (scores, {"orig": cl, "none": np.zeros((len(y), 0))}, y)
        folds[name] = E.fold_of(E.groups_of(load_jsonl(f"{ROOT}/{tp}"), ids))
    return data, folds


def probe(variant, tag):
    """The answer-only probe of v6_answer_cf.build, same pairs, folds and model; returns predictions."""
    rng = random.Random(CF.SEED)
    out = {"a": f"{ROOT}/data_v6", "b": f"{ROOT}/data_v6b", "c": f"{ROOT}/data_v8"}[variant]
    cues = CF.CUES_C if variant == "c" else CF.CUES
    gen = load_jsonl(f"{out}/cf_gen.jsonl")
    if variant in ("b", "c"):
        items, support = [], {i["pair"]: i for i in gen if i["edit"] == "support" and i["claim_p_sup"] >= 0.8}
        for i in gen:
            if i["edit"] == "support" or i["original_states_edited"] >= 0.5:
                continue
            if i["edit"] == "fabricate":
                s = support.get(i["pair"])
                if i["claim_p_sup"] > 0.2 or s is None:
                    continue
                i = {**i, "original": s["edited"], "changed": f"{s['changed']} | {i['changed']}"}
            items.append(i)
    else:
        items = [i for i in gen if i["original_states_edited"] < 0.5]
    balanced = []
    for split in ("train", "val"):
        part = [i for i in items if i["split"] == split]
        dropped = set()
        for rx in cues.values():
            live = [n for n in range(len(part)) if n not in dropped]
            in_o = sum(bool(rx.search(part[n]["original"])) for n in live)
            in_e = sum(bool(rx.search(part[n]["edited"])) for n in live)
            cand = [n for n in live if rx.search(part[n]["edited"]) and not rx.search(part[n]["original"])]
            rng.shuffle(cand)
            dropped |= set(cand[:max(0, in_e - in_o)])
        balanced += [i for n, i in enumerate(part) if n not in dropped]
    tr = [(build_prompt(i["q"], i["k"], text), lab, f"cf_{i['edit']}", n)
          for n, i in enumerate(balanced) if i["split"] == "train"
          for text, lab in ((i["original"], 0), (i["edited"], 1))]
    texts = [t.split("### Answer:\n")[1].split("\n\n### Response")[0] for t, _, _, _ in tr]
    y = np.array([lab for _, lab, _, _ in tr], int)
    kinds = [k for _, _, k, _ in tr]
    pred = np.zeros(len(tr))
    for a, b in GroupKFold(5).split(texts, y, [g for _, _, _, g in tr]):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(vec.fit_transform([texts[k] for k in a]), y[a])
        pred[b] = clf.predict_proba(vec.transform([texts[k] for k in b]))[:, 1]
    auc = float(roc_auc_score(y, pred))
    stored = json.load(open(f"{ROOT}/analysis/{tag}_cf.json"))["answer_only_probe_auc"]
    assert abs(auc - stored) < 1e-9, (tag, auc, stored)
    r = {"n": len(y), "auc": auc, "acc": acc(pred, y), "by_edit": {}}
    for k in sorted(set(kinds)):
        idx = [j for j, e in enumerate(kinds) if e == k]
        r["by_edit"][k] = {"n": len(idx), "auc": float(roc_auc_score(y[idx], pred[idx])), "acc": acc(pred[idx], y[idx])}
    return r


def main():
    data, folds = load_sets()
    stored = json.load(open(f"{ROOT}/analysis/step1_eval.json"))
    S.PLAN = [(f"{j} alone", [j], "none") for j in JUDGES] + \
             [(f"core3 + {j}", ["base", j], "orig") for j in JUDGES if j != "base"] + [("core3", ["base"], "orig")]
    lodo = S.lodo(data)
    res = {}
    for name, (scores, _, y) in data.items():
        r = {"n": int(len(y)), "share_hallucinated": float(y.mean()), "judge_alone": {}, "core3_plus_judge_lodo": {}}
        for j in JUDGES:
            p_cv = E.cv_predict(scores[j][:, None], y, folds[name])
            r["judge_alone"][j] = {"own": float(((scores[j] > 0) == y).mean()), "lodo": lodo[name][f"{j} alone"]["acc"],
                                   "cv": acc(p_cv, y), "auc": float(roc_auc_score(y, scores[j]))}
            if j != "base":
                lab = f"core3 + {j}"
                r["core3_plus_judge_lodo"][j] = lodo[name][lab]["acc"]
                assert abs(lodo[name][lab]["acc"] - stored["lodo"][name][lab]["acc"]) < 1e-9, (name, lab)
        r["core3_lodo"] = lodo[name]["core3"]["acc"]
        res[name] = r
        print(f"\n== {name} (n={len(y)}, hallucinated {y.mean():.0%}); core3 alone LODO acc {r['core3_lodo']:.3f}")
        for j in JUDGES:
            a = r["judge_alone"][j]
            print(f"  {j:<5} alone: own {a['own']:.3f}  lodo {a['lodo']:.3f}  cv {a['cv']:.3f}  (AUC {a['auc']:.3f})"
                  + (f"   core3 + {j} LODO {r['core3_plus_judge_lodo'][j]:.3f}" if j != "base" else ""))
    res["probe"] = {tag: probe(v, tag) for v, tag in (("a", "v6"), ("b", "v6b"), ("c", "v8"))}
    print("\n== answer-only probe on each version's new training pairs (0.5 = no shortcut)")
    for tag, r in res["probe"].items():
        print(f"  {tag:<4} n={r['n']} acc {r['acc']:.3f} (AUC {r['auc']:.3f}) | "
              + ", ".join(f"{k[3:]} {v['acc']:.3f}" for k, v in r["by_edit"].items()))
    json.dump(res, open(f"{ROOT}/analysis/version_accuracy.json", "w"), indent=2)


if __name__ == "__main__":
    main()
