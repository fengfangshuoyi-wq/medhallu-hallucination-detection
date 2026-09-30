"""Per-slice accuracy / AUROC on test_v3, plus the probe-adversarial subset.

probe_wrong: test examples that an answer-only naive Bayes (fit on the v1
training data, i.e. the shortcut the v1 model was exposed to) gets WRONG.
A detector relying on answer surface fails here; a grounded one should not.
Reported as balanced accuracy (mean of per-label accuracy).

Usage: python3 analysis/slice_analysis.py [eval_json ...]
"""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from nb_probe import NB, load_jsonl
from paths import ROOT

SLICES = {"clean": ("para_gt", "para_hall"), "hard": ("gt", "swapped_gt"),
          "original": ("gt", "hallucinated"), "all": None}


def auroc(pos, neg):
    """P(score_pos > score_neg), ties count half."""
    s = sorted([(x, 1) for x in pos] + [(x, 0) for x in neg])
    rank_sum, i = 0.0, 0
    while i < len(s):
        j = i
        while j < len(s) and s[j][0] == s[i][0]:
            j += 1
        r = (i + j + 1) / 2
        rank_sum += r * sum(1 for k in range(i, j) if s[k][1])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def bal_acc(idx, test, preds):
    per = {}
    for lab in ("Hallucinated", "Not Hallucinated"):
        ii = [i for i in idx if test[i]["completion"] == lab]
        if ii:
            per[lab] = sum(preds[i]["pred"] == lab for i in ii) / len(ii)
    return sum(per.values()) / len(per), len(idx)


def main():
    test = load_jsonl(f"{ROOT}/data_v3/test_v3.jsonl")
    nb = NB().fit(load_jsonl(f"{ROOT}/data/train.jsonl"))
    probe_ok = [(nb.logodds_h(r) > 0) == (r["completion"] == "Hallucinated") for r in test]
    sl_idx = {k: [i for i, r in enumerate(test) if v is None or r["type"] in v]
              for k, v in SLICES.items()}
    print("answer-only probe (fit on v1 train) balanced acc per slice:")
    for k, idx in sl_idx.items():
        fake = [{"pred": ("Hallucinated" if (probe_ok[i] == (test[i]["completion"] == "Hallucinated")) else "Not Hallucinated")} for i in range(len(test))]
        print(f"  {k:<9} {bal_acc(idx, test, fake)[0]:.3f}")

    files = sys.argv[1:] or sorted(glob.glob(f"{ROOT}/output/eval_*_on_test_v3.json"))
    print(f"\n{'model':<6}" + "".join(f"{k + ' acc':>13}{k + ' auc':>11}" for k in SLICES)
          + f"{'probe_wrong(clean)':>20}{'probe_wrong(all)':>18}")
    for f in files:
        d = json.load(open(f))
        if "preds" not in d:
            continue
        preds = d["preds"]
        name = os.path.basename(f).split("_on_")[0].replace("eval_", "")
        row = f"{name:<6}"
        for k, idx in sl_idx.items():
            acc, _ = bal_acc(idx, test, preds)
            pos = [preds[i]["margin"] for i in idx if test[i]["completion"] == "Hallucinated"]
            neg = [preds[i]["margin"] for i in idx if test[i]["completion"] != "Hallucinated"]
            row += f"{acc:>13.3f}{auroc(pos, neg):>11.3f}"
        for k in ("clean", "all"):
            idx = [i for i in sl_idx[k] if not probe_ok[i]]
            acc, n = bal_acc(idx, test, preds)
            row += f"{acc:>13.3f} (n={n})"
        print(row)


if __name__ == "__main__":
    main()
