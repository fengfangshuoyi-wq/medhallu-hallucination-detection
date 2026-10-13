"""SHAP analysis and feature selection for the Week 9 calibrator.

Features per answer (14):
  11 claim-level aggregates from analysis/claims_eval.py (claim_features),
  base_margin   answer-level score of the untuned model (the fused signal),
  answer_words  answer length in words           } surface features, included
  yes_no_start  answer starts with Yes/No         } to check for shortcuts
(n_claims, one of the 11, is also a surface feature.)

Calibrators: logistic regression (as in Week 9) and gradient boosting
(non-linear; exact TreeSHAP). Everything uses 5-fold cross-validation
grouped by source question/document; SHAP values are computed on the
held-out fold only.

Feature selection is nested: inside each outer fold, features are ranked by
mean |SHAP| of a gradient-boosting model fitted on that fold's TRAINING part
only; the top-k features are then evaluated on the held-out fold.

Outputs: analysis/shap_results.json, analysis/figs/shap_*.png
"""
import json, os, re, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import claims_eval as E
from claims_common import load_jsonl, parse
from paths import ROOT

SETS = {"MedHallu": ("data_v3/test_v3.jsonl", "test_v3", ""),
        "RAGTruth": ("data_ragtruth/test_qa.jsonl", "ragtruth", "_focus"),
        "HaluBench": ("data_halubench/test.jsonl", "halubench", "_focus")}
NAMES = E.FEATURES + ["base_margin", "answer_words", "yes_no_start"]
SURFACE = {"n_claims", "answer_words", "yes_no_start"}
CORR_GROUP = 0.9          # |Spearman rho| above which features count as one group
SEED = 42


def build(name):
    tp, tag, suf = SETS[name]
    rows = load_jsonl(f"{ROOT}/{tp}")
    recs = load_jsonl(f"{ROOT}/output/claims/full_{tag}{suf}.jsonl")
    ids = [r["id"] for r in recs]
    base = json.load(open(f"{ROOT}/output/eval_base_on_{tag}.json"))["preds"]
    X = []
    for r in recs:
        _, _, a = parse(rows[r["id"]]["prompt"])
        X.append(E.claim_features(r) + [base[r["id"]]["margin"], len(a.split()),
                                        float(bool(re.match(r"\s*(yes|no)\b", a, re.I)))])
    y = np.array([r["gold"] == "Hallucinated" for r in recs], float)
    types = np.array([str(r.get("type")) for r in recs])
    folds = E.fold_of(E.groups_of(rows, ids))
    return np.array(X, float), y, folds, types


def fit_lr(X, y):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y)
    return sc, m


def fit_gb(X, y):
    return GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                      subsample=0.8, random_state=SEED).fit(X, y)


def cv_shap(X, y, folds):
    """Out-of-fold predictions and SHAP values (log-odds scale) for LR and GB."""
    n, f = X.shape
    out = {k: {"p": np.zeros(n), "shap": np.zeros((n, f))} for k in ("lr", "gb")}
    for k in range(E.K):
        tr, te = folds != k, folds == k
        sc, lr = fit_lr(X[tr], y[tr])
        out["lr"]["p"][te] = lr.predict_proba(sc.transform(X[te]))[:, 1]
        out["lr"]["shap"][te] = shap.LinearExplainer(lr, sc.transform(X[tr])).shap_values(sc.transform(X[te]))
        gb = fit_gb(X[tr], y[tr])
        out["gb"]["p"][te] = gb.predict_proba(X[te])[:, 1]
        out["gb"]["shap"][te] = shap.TreeExplainer(gb).shap_values(X[te])
    return out


def corr_groups(X):
    """Greedy grouping of features with |Spearman rho| > CORR_GROUP."""
    R = np.corrcoef(np.argsort(np.argsort(X, axis=0), axis=0).T)
    left, groups = list(range(X.shape[1])), []
    while left:
        i = left.pop(0)
        g = [i] + [j for j in left if abs(R[i, j]) > CORR_GROUP]
        left = [j for j in left if j not in g]
        groups.append(g)
    return groups, R


def nested_selection(X, y, folds, cols):
    """For k = 1..len(cols): rank features on each outer TRAIN part, evaluate top-k on its test part."""
    n = len(y)
    curves = {m: {k: np.zeros(n) for k in range(1, len(cols) + 1)} for m in ("lr", "gb")}
    picks = {k: [] for k in range(1, len(cols) + 1)}
    for f in range(E.K):
        tr, te = folds != f, folds == f
        gb = fit_gb(X[tr][:, cols], y[tr])
        imp = np.abs(shap.TreeExplainer(gb).shap_values(X[tr][:, cols])).mean(0)
        order = [cols[i] for i in np.argsort(-imp)]
        for k in range(1, len(cols) + 1):
            sel = order[:k]
            picks[k].append(sel)
            sc, lr = fit_lr(X[tr][:, sel], y[tr])
            curves["lr"][k][te] = lr.predict_proba(sc.transform(X[te][:, sel]))[:, 1]
            curves["gb"][k][te] = fit_gb(X[tr][:, sel], y[tr]).predict_proba(X[te][:, sel])[:, 1]
    res = {m: {k: {"auc": E.auc(p, y), "ece": E.ece(p, y), "acc": float(np.mean((p > 0.5) == y))}
               for k, p in d.items()} for m, d in curves.items()}
    return res, picks


def main():
    figdir = f"{ROOT}/analysis/figs"
    os.makedirs(figdir, exist_ok=True)
    results, ranks = {}, {}
    for name in SETS:
        X, y, folds, types = build(name)
        cv = cv_shap(X, y, folds)
        groups, R = corr_groups(X)
        r = {"n": int(len(y)), "pos_rate": float(y.mean()), "models": {}, "groups": [[NAMES[i] for i in g] for g in groups]}
        for m in ("lr", "gb"):
            p, S = cv[m]["p"], cv[m]["shap"]
            imp = np.abs(S).mean(0)
            gimp = {"+".join(NAMES[i] for i in g): float(np.abs(S[:, g].sum(1)).mean()) for g in groups}
            surface_share = float(np.abs(S[:, [NAMES.index(s) for s in SURFACE]]).sum() / np.abs(S).sum())
            r["models"][m] = {"auc": E.auc(p, y), "ece": E.ece(p, y), "acc": float(np.mean((p > 0.5) == y)),
                              "importance": {NAMES[i]: float(imp[i]) for i in np.argsort(-imp)},
                              "group_importance": dict(sorted(gimp.items(), key=lambda kv: -kv[1])),
                              "surface_share": surface_share}
            if name == "MedHallu":
                orig = np.isin(types, ("gt", "hallucinated"))
                r["models"][m]["original_slice"] = {"auc": E.auc(p[orig], y[orig]), "acc": float(np.mean((p[orig] > 0.5) == y[orig]))}
        ranks[name] = np.argsort(np.argsort(-np.abs(cv["gb"]["shap"]).mean(0)))
        sel, picks = nested_selection(X, y, folds, list(range(len(NAMES))))
        r["selection"] = {m: {str(k): v for k, v in d.items()} for m, d in sel.items()}
        r["selection_frequency_top5"] = {NAMES[i]: sum(i in s for s in picks[5]) for i in range(len(NAMES))}
        claim_only = [i for i, nme in enumerate(NAMES) if nme not in SURFACE and nme != "base_margin"]
        sel_c, _ = nested_selection(X, y, folds, claim_only)
        r["selection_claims_only"] = {m: {str(k): v for k, v in d.items()} for m, d in sel_c.items()}
        results[name] = r

        # figures: SHAP bar (GB) and beeswarm (GB)
        plt.figure()
        shap.summary_plot(cv["gb"]["shap"], X, feature_names=NAMES, plot_type="bar", show=False, max_display=14)
        plt.title(f"{name}: mean |SHAP| (gradient boosting, out-of-fold)"); plt.tight_layout()
        plt.savefig(f"{figdir}/shap_bar_{name}.png", dpi=150); plt.close("all")
        plt.figure()
        shap.summary_plot(cv["gb"]["shap"], X, feature_names=NAMES, show=False, max_display=14)
        plt.title(f"{name}: SHAP values per answer"); plt.tight_layout()
        plt.savefig(f"{figdir}/shap_beeswarm_{name}.png", dpi=150); plt.close("all")
        # selection curve
        fig, ax = plt.subplots(figsize=(6, 4))
        ks = sorted(int(k) for k in r["selection"]["gb"])
        for m, st in (("lr", "--"), ("gb", "-")):
            ax.plot(ks, [r["selection"][m][str(k)]["auc"] for k in ks], st, marker="o", ms=3, label=f"{m.upper()} AUC")
        ax.set_xlabel("number of top-ranked features kept"); ax.set_ylabel("out-of-fold AUC")
        ax.set_title(f"{name}: nested SHAP feature selection"); ax.legend(); fig.tight_layout()
        fig.savefig(f"{figdir}/shap_selection_{name}.png", dpi=150); plt.close(fig)

    names = list(SETS)
    agree = {f"{a} vs {b}": float(np.corrcoef(ranks[a], ranks[b])[0, 1]) for i, a in enumerate(names) for b in names[i + 1:]}
    results["_ranking_agreement_spearman"] = agree
    json.dump(results, open(f"{ROOT}/analysis/shap_results.json", "w"), indent=2)

    # console summary
    for name in names:
        r = results[name]
        print(f"\n== {name} (n={r['n']}, hallucinated {r['pos_rate']:.0%})")
        for m in ("lr", "gb"):
            mm = r["models"][m]
            extra = f"  original slice AUC {mm['original_slice']['auc']:.3f}" if "original_slice" in mm else ""
            print(f"  {m.upper()} all 14 features: AUC {mm['auc']:.3f}  ECE {mm['ece']:.3f}  acc {mm['acc']:.1%}  surface share of |SHAP| {mm['surface_share']:.1%}{extra}")
        print("  GB importance (mean |SHAP|, log-odds):")
        for f, v in list(r["models"]["gb"]["importance"].items()):
            print(f"     {f:24s} {v:.3f}")
        print("  correlated groups (|rho|>0.9) with GB group importance:")
        for g, v in list(r["models"]["gb"]["group_importance"].items())[:6]:
            print(f"     {v:.3f}  {g}")
        print("  nested selection (GB / LR AUC by number of features kept):")
        print("     k:  " + " ".join(f"{k:>5d}" for k in range(1, 15)))
        for m in ("gb", "lr"):
            print(f"    {m}:  " + " ".join(f"{r['selection'][m][str(k)]['auc']:5.3f}" for k in range(1, 15)))
        print("  times in top-5 across folds:", {k: v for k, v in r["selection_frequency_top5"].items() if v})
    print("\nranking agreement between datasets (Spearman, GB importance):", {k: round(v, 2) for k, v in agree.items()})


if __name__ == "__main__":
    main()
