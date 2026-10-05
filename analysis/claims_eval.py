"""Turn claim probabilities into p_hallucination and evaluate it.

For each answer, claim-level probabilities from code/claims_run.py become a
small feature vector. A logistic-regression calibrator maps features to
p_hallucination; it is fitted with 5-fold GROUPED cross-validation (groups =
source question/document, so paired answers never sit in different folds),
and every reported number uses out-of-fold predictions only.

Compared, on identical rows:
  zero-shot   noisy-OR of per-claim risk, no fitting at all
  claims-cv   calibrator on claim features (5-fold grouped CV)
  v4-cv       the Week 8 answer-level classifier, Platt-calibrated the same way
  fused-cv    claim features + v4 score (a Confidence-style signal fusion)

Metrics: AUC (ranking), ECE and Brier (calibration), AURC (area under the
risk-coverage curve: error rate when only the lowest-risk answers are
delivered; lower is better).

Usage: python3 analysis/claims_eval.py <name> <test.jsonl> <claims.jsonl> [v4_eval.json]
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from claims_common import load_jsonl, parse
from paths import ROOT

K = 5
# CLAIMS_VERIFIER=ft: use the fine-tuned claim verifier (p_ft) as the direct view
USE_FT = os.environ.get("CLAIMS_VERIFIER") == "ft"
SLICES = {"test_v3": {"clean": ("para_gt", "para_hall"), "hard": ("gt", "swapped_gt"),
                      "original": ("gt", "hallucinated")},
          "halubench": {s: (s,) for s in ("covidQA", "pubmedQA", "FinanceBench", "DROP")}}
FEATURES = ["max_lo_unsup", "mean_lo_unsup", "max_lo_con", "max_lo_nm", "max_lo_risk",
            "nor_unsup", "nor_risk", "max_lo_false", "n_claims",
            "max_lo_unsup_direct", "max_lo_unsup_reasoned"]
ZERO_SHOT = "max_lo_unsup"       # no fitting: the least-supported claim decides


def view(c, which):
    """Verification probabilities of one claim. Numeric claims have two views:
    the direct one-token verdict and the reason-then-score verdict. 'mean'
    averages them (pilot: best on average across the three benchmarks; the
    reasoned view alone is stricter and over-flags author-written MedHallu
    conclusions, the direct view alone misses computed numbers)."""
    if USE_FT and "p_ft" in c:
        d = c["p_ft"]                       # fine-tuned verifier (5-fold CV ensemble)
    elif "p_direct" in c:
        d = c["p_direct"]
    else:
        d = (c["p_sup"], c["p_con"], c["p_nm"])
    if "p_direct" not in c:                 # no reasoned view for non-numeric claims
        return tuple(d)
    r = (c["p_sup"], c["p_con"], c["p_nm"])
    if which == "reasoned":
        return r
    return tuple(d) if which == "direct" else tuple((x + y) / 2 for x, y in zip(d, r))


def claim_features(rec):
    """Log-odds rather than probabilities: the verifier saturates near 0/1,
    and log-odds keep the ordering among those saturated cases."""
    c = [dict(x, **dict(zip(("p_sup", "p_con", "p_nm"), view(x, "mean")))) for x in rec["claims"]]
    eps = 1e-7
    lo_sup = lambda which: max(np.log(1 - np.clip(view(x, which)[0], eps, 1 - eps))
                               - np.log(np.clip(view(x, which)[0], eps, 1 - eps)) for x in rec["claims"])
    P = lambda k: np.clip(np.array([x[k] for x in c], dtype=float), eps, 1 - eps)
    sup, con, nm, false = P("p_sup"), P("p_con"), P("p_nm"), P("p_false")
    risk = np.clip(con + nm * false, eps, 1 - eps)
    lo = lambda p: np.log(p) - np.log(1 - p)
    nor = lambda p: 1 - np.prod(1 - p)
    return [lo(1 - sup).max(), lo(1 - sup).mean(), (np.log(con) - np.log(sup)).max(),
            (np.log(nm) - np.log(sup)).max(), lo(risk).max(), nor(1 - sup), nor(risk),
            lo(false).max(), len(c), lo_sup("direct"), lo_sup("reasoned")]


def groups_of(rows, ids):
    g = []
    for i in ids:
        q, k, _ = parse(rows[i]["prompt"])
        g.append(int(hashlib.md5((q + k[:200]).encode()).hexdigest(), 16))
    return np.array(g)


def fold_of(groups):
    uniq = sorted(set(groups))
    rng = np.random.RandomState(42)
    rng.shuffle(uniq)
    f = {g: n % K for n, g in enumerate(uniq)}
    return np.array([f[g] for g in groups])


def fit_logreg(X, y, l2=10.0, iters=50):
    """Newton-Raphson logistic regression with L2 (features standardised)."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
    w = np.zeros(Z.shape[1])
    R = l2 * np.eye(Z.shape[1]); R[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + R @ w
        H = Z.T @ (Z * (p * (1 - p))[:, None]) + R
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return lambda Xn: 1 / (1 + np.exp(-np.hstack([np.ones((len(Xn), 1)), (Xn - mu) / sd]) @ w))


def cv_predict(X, y, folds):
    out = np.zeros(len(y))
    for k in range(K):
        tr, te = folds != k, folds == k
        out[te] = fit_logreg(X[tr], y[tr])(X[te])
    return out


def auc(s, y):
    s, y = np.asarray(s), np.asarray(y)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort().astype(float) + 1
    # average ranks for ties
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y)
    e = 0.0
    for b in range(bins):
        m = (p >= b / bins) & (p < (b + 1) / bins if b < bins - 1 else p <= 1)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def aurc(p, y):
    order = np.argsort(p)                      # deliver the lowest-risk answers first
    err = np.cumsum(np.asarray(y)[order]) / np.arange(1, len(y) + 1)
    return err.mean()


def metrics(p, y):
    return {"auc": auc(p, y), "ece": ece(p, y), "brier": float(np.mean((np.asarray(p) - y) ** 2)),
            "aurc": aurc(p, y), "n": int(len(y)), "pos_rate": float(np.mean(y))}


def main():
    name, test_path, claims_path = sys.argv[1:4]
    v4_path = sys.argv[4] if len(sys.argv) > 4 else None
    exclude = sys.argv[5] if len(sys.argv) > 5 else None
    rows = load_jsonl(test_path)
    recs = load_jsonl(claims_path)
    if exclude:
        # rows used for design decisions (pilots) are left out of this report
        seen = {r["id"] for r in load_jsonl(exclude)}
        recs = [r for r in recs if r["id"] not in seen]
    ids = [r["id"] for r in recs]
    y = np.array([r["gold"] == "Hallucinated" for r in recs], dtype=float)
    types = [r.get("type") for r in recs]
    X = np.array([claim_features(r) for r in recs])
    folds = fold_of(groups_of(rows, ids))

    preds = {"zero-shot": 1 / (1 + np.exp(-X[:, FEATURES.index(ZERO_SHOT)])),
             "claims-cv": cv_predict(X, y, folds)}
    if v4_path and os.path.exists(v4_path):
        m = np.array([json.load(open(v4_path))["preds"][i]["margin"] for i in ids])[:, None]
        preds["v4-cv"] = cv_predict(m, y, folds)
        preds["fused-cv"] = cv_predict(np.hstack([X, m]), y, folds)

    report = {"name": name, "n": len(y), "parse_ok": float(np.mean([r["parse_ok"] for r in recs])),
              "claims_per_answer": float(X[:, FEATURES.index("n_claims")].mean()), "overall": {}, "slices": {}}
    for k, p in preds.items():
        report["overall"][k] = metrics(p, y)
    key = next((s for s in SLICES if s in test_path), None)
    for sl, tset in (SLICES.get(key) or {}).items():
        idx = np.array([t in tset for t in types])
        if idx.sum() and len(set(y[idx])) == 2:
            report["slices"][sl] = {k: metrics(p[idx], y[idx]) for k, p in preds.items()}

    print(f"\n== {name}: n={len(y)}  parse_ok={report['parse_ok']:.3f}  "
          f"claims/answer={report['claims_per_answer']:.2f}  5-fold grouped CV")
    print(f"  {'slice':<14}{'method':<11}{'AUC':>7}{'ECE':>7}{'Brier':>7}{'AURC':>7}")
    for sl, block in [("ALL", report["overall"])] + list(report["slices"].items()):
        for k, mt in block.items():
            print(f"  {sl:<14}{k:<11}{mt['auc']:7.3f}{mt['ece']:7.3f}{mt['brier']:7.3f}{mt['aurc']:7.3f}")
    out = os.path.join(ROOT, "analysis", f"claims_results_{name}.json")
    json.dump(report, open(out, "w"), indent=2)
    # out-of-fold predictions, for error analysis and for the Confidence module
    oof = os.path.join(ROOT, "output", f"claims_oof_{name}.jsonl")
    with open(oof, "w") as f:
        for i, r in enumerate(recs):
            f.write(json.dumps({"id": r["id"], "gold": r["gold"], "type": r.get("type"),
                                **{k: float(p[i]) for k, p in preds.items()}}) + "\n")
    print(f"  saved {out}")


if __name__ == "__main__":
    main()
