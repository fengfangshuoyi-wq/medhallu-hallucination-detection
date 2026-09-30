"""v3b: adversarially filter data_v3/train.jsonl against the answer-only probe.

Even after paraphrasing both classes (v3), an answer-only naive Bayes still
scores ~82% on test_clean: MedHallu hallucinations are shorter and more
assertive than the hedged real conclusions, and paraphrasing preserves that.

Following adversarial filtering (Le Bras et al. 2020, AFLite), we fit the
probe on one half of train, score the other half (2-fold cross-fitting), and
keep the examples where the probe is least confident EITHER way (smallest
|log-odds|). Sorting by gold-label confidence instead would keep the
examples the probe gets confidently WRONG, which just inverts the shortcut
(probe acc 9.6% on the kept set = a 90% reverse cue).
Classes stay 1:1. The model then cannot reach low loss from answer surface
alone and has to compare the answer with the knowledge.
"""
import json, os, random, shutil, sys

sys.path.insert(0, os.path.dirname(__file__))
from nb_probe import NB, load_jsonl

SRC = "/scratch/pp62/yf1199/data_v3"
OUT = "/scratch/pp62/yf1199/data_v3b"
KEEP_PER_LABEL = 4000
SEED = 42


def main():
    rows = load_jsonl(os.path.join(SRC, "train.jsonl"))
    rng = random.Random(SEED)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    folds = [idx[::2], idx[1::2]]
    margin = {}
    for k in (0, 1):
        nb = NB().fit([rows[i] for i in folds[1 - k]])
        for i in folds[k]:
            lo = nb.logodds_h(rows[i])
            # probe confidence in the GOLD label; low = hard for the probe
            margin[i] = lo if rows[i]["completion"] == "Hallucinated" else -lo

    kept = []
    for lab in ("Hallucinated", "Not Hallucinated"):
        cand = sorted((i for i in idx if rows[i]["completion"] == lab),
                      key=lambda i: abs(margin[i]))
        kept += cand[:KEEP_PER_LABEL]
    rng.shuffle(kept)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "train.jsonl"), "w", encoding="utf-8") as f:
        for i in kept:
            f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
    shutil.copy(os.path.join(SRC, "val.jsonl"), os.path.join(OUT, "val.jsonl"))

    from collections import Counter
    print("kept", len(kept), dict(Counter(rows[i]["type"] for i in kept)))
    print("probe acc on kept (cross-fitted): %.3f" % (sum(margin[i] > 0 for i in kept) / len(kept)))
    print("probe acc on all  (cross-fitted): %.3f" % (sum(m > 0 for m in margin.values()) / len(margin)))


if __name__ == "__main__":
    main()
