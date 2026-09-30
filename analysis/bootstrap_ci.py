"""Paired bootstrap 95% CIs for AUROC on the transfer tests.

Resamples test examples (stratified by label) and recomputes every model's
AUROC on the same resample, so differences between models are paired.
Prints each model's AUC with CI, and the CI of (model - reference).
Usage: python3 analysis/bootstrap_ci.py [ref_model]   (default ref: v1)
"""
import json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from paths import ROOT

MODELS = ["base", "v1", "v2", "v3", "v3full", "v4rt", "v4"]
TESTS = {"ragtruth": "data_ragtruth/test_qa.jsonl", "halubench": "data_halubench/test.jsonl"}
B = 1000


def auroc(pos, neg):
    # Mann-Whitney U via sorting; ties count half
    allv = sorted([(x, 1) for x in pos] + [(x, 0) for x in neg])
    rank, i, rs = 1, 0, 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (rank + rank + (j - i) - 1) / 2
        rs += r * sum(1 for k in range(i, j) if allv[k][1])
        rank += j - i
        i = j
    return (rs - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def ci(v):
    v = sorted(v)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def main():
    ref = sys.argv[1] if len(sys.argv) > 1 else "v1"
    rng = random.Random(0)
    for t, path in TESTS.items():
        gold = [json.loads(l)["completion"] == "Hallucinated" for l in open(f"{ROOT}/{path}")]
        pos_i = [i for i, g in enumerate(gold) if g]
        neg_i = [i for i, g in enumerate(gold) if not g]
        m = {}
        for name in MODELS:
            p = f"{ROOT}/output/eval_{name}_on_{t}.json"
            if os.path.exists(p):
                m[name] = [x["margin"] for x in json.load(open(p))["preds"]]
        boots = {k: [] for k in m}
        for _ in range(B):
            bp = [rng.choice(pos_i) for _ in pos_i]
            bn = [rng.choice(neg_i) for _ in neg_i]
            for k, s in m.items():
                boots[k].append(auroc([s[i] for i in bp], [s[i] for i in bn]))
        print(f"\n== {t} (n_pos={len(pos_i)}, n_neg={len(neg_i)}, B={B}); diff vs {ref}")
        for k in m:
            full = auroc([m[k][i] for i in pos_i], [m[k][i] for i in neg_i])
            lo, hi = ci(boots[k])
            line = f"  {k:<7} AUC {full:.3f} [{lo:.3f}, {hi:.3f}]"
            if ref in boots and k != ref:
                d = [a - b for a, b in zip(boots[k], boots[ref])]
                dlo, dhi = ci(d)
                sig = "*" if dlo > 0 or dhi < 0 else " "
                line += f"   diff {sum(d)/B:+.3f} [{dlo:+.3f}, {dhi:+.3f}] {sig}"
            print(line)


if __name__ == "__main__":
    main()
