"""Why the holdout accuracies (Week 11 slide 6) are higher than the test-set ones (slide 5): the same
settings side by side (exploratory, 2026-10-28). HaluBench PubMedQA / CovidQA, test vs untouched holdout:
  own          the judge's own verdict (margin > 0), no calibrator;
  no_source    core3 + judge, LR fitted on the two OTHER medical test sets (equal weight), never a
               label of this source: step1_eval's LODO on the test set, the same calibrator on the holdout;
  with_source  core3 + judge, LR fitted on all three medical test sets (equal weight): holdout_eval's
               'transfer' on the holdout; on the test set the same, with this source's own rows
               5-fold cross-fitted (the predicted fold is never in the fit).
Accuracy at p = 0.5 with a 95% binomial interval. -> analysis/test_vs_holdout.json
"""
import json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import claims_eval as E
from paths import ROOT
import holdout_eval as H

JUDGES = ["base", "v4", "v6", "v6b", "v8"]
CONFIGS = [("core3", ["base"])] + [(f"core3 + {j}", ["base", j]) for j in JUDGES[1:]]


def fit(parts, need):
    """LR calibrator on the given (scores, y) parts, equal weight per part, as step1_eval / holdout_eval."""
    cols = need + ["mean_unsup", "worst_num"]
    X = lambda m: np.column_stack([m[c] for c in cols])
    Xtr = np.vstack([X(m) for m, _ in parts]); ytr = np.concatenate([y for _, y in parts])
    w = np.concatenate([np.full(len(y), len(ytr) / len(parts) / len(y)) for _, y in parts])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    clf = LogisticRegression(C=1.0, max_iter=5000).fit((Xtr - mu) / sd, ytr, sample_weight=w)
    return lambda m: clf.predict_proba((X(m) - mu) / sd)[:, 1]


def cell(correct):
    p, n = float(np.mean(correct)), len(correct)
    return {"acc": p, "n": n, "ci95": 1.96 * float(np.sqrt(p * (1 - p) / n))}


def sub(m, idx):
    return {k: v[idx] for k, v in m.items()}


def main():
    tr = {n: H.load(*a) for n, *a in H.TRAIN}
    ho = {n.replace(" holdout", ""): H.load(*a) for n, *a in H.HOLDOUT}
    stored_lodo = json.load(open(f"{ROOT}/analysis/step1_eval.json"))["lodo"]
    stored_ho = json.load(open(f"{ROOT}/analysis/holdout_eval.json"))
    res = {}
    for src in ("PubMedQA", "CovidQA"):
        (mt, yt, gt), (mh, yh, _) = tr[src], ho[src]
        others = [tr[n][:2] for n in tr if n != src]
        r = {"share_hallucinated": {"test": float(yt.mean()), "holdout": float(yh.mean())}, "own": {}, "no_source": {}, "with_source": {}}
        for j in JUDGES:
            r["own"][j] = {"test": cell((mt[j] > 0) == yt), "holdout": cell((mh[j] > 0) == yh)}
        folds = E.fold_of(gt)
        for label, need in CONFIGS:
            f = fit(others, need)
            r["no_source"][label] = {"test": cell((f(mt) >= .5) == yt), "holdout": cell((f(mh) >= .5) == yh)}
            assert abs(r["no_source"][label]["test"]["acc"] - stored_lodo[src][label]["acc"]) < 1e-9, (src, label)
            f3 = fit(others + [(mt, yt)], need)
            p = np.zeros(len(yt))
            for k in range(E.K):
                te = folds == k
                p[te] = fit(others + [(sub(mt, ~te), yt[~te])], need)(sub(mt, te))
            r["with_source"][label] = {"test": cell((p >= .5) == yt), "holdout": cell((f3(mh) >= .5) == yh)}
            assert abs(r["with_source"][label]["holdout"]["acc"] - stored_ho[f"{src} holdout"]["transfer"][label]["acc"]) < 1e-9, (src, label)
        res[src] = r
        print(f"\n== {src}: test n={len(yt)} ({yt.mean():.0%} hallucinated), holdout n={len(yh)} ({yh.mean():.0%})")
        for setting in ("own", "no_source", "with_source"):
            print(f"  -- {setting}")
            for label, c in r[setting].items():
                t, h = c["test"], c["holdout"]
                d = h["acc"] - t["acc"]; ci = 1.96 * np.sqrt((t["ci95"] / 1.96) ** 2 + (h["ci95"] / 1.96) ** 2)
                print(f"     {label:<12} test {t['acc']:.3f} ±{t['ci95']:.3f} | holdout {h['acc']:.3f} ±{h['ci95']:.3f} | diff {d:+.3f} ±{ci:.3f}")
    json.dump(res, open(f"{ROOT}/analysis/test_vs_holdout.json", "w"), indent=2)


if __name__ == "__main__":
    main()
