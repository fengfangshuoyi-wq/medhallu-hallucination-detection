"""Final comparison: MedHallu slices, RAGTruth transfer, calibration, seeds.

For every model with output/eval_<m>_on_{test_v3,ragtruth,val3}.json:
  * test_v3 slices (balanced acc at the default 0 threshold, and AUROC)
  * RAGTruth QA balanced acc + AUROC (cross-dataset, no style cue)
  * calibrated: threshold on the label log-likelihood margin chosen to
    maximise balanced acc on data_v3/val, then applied unchanged to test
  * v3 seeds (v3 = seed 42, v3s1, v3s2): mean +- std
"""
import json, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, HERE)
from slice_analysis import auroc
from paths import ROOT

MODELS = ["base", "v1", "v2", "v3", "v3s1", "v3s2", "v3b", "v3full", "v4rt", "v4"]
HB_SUBSETS = ["DROP", "FinanceBench", "covidQA", "pubmedQA"]
SLICES = {"clean": ("para_gt", "para_hall"), "hard": ("gt", "swapped_gt"),
          "original": ("gt", "hallucinated"), "all": None}
H = "Hallucinated"


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


TESTS = {"test_v3": jl(f"{ROOT}/data_v3/test_v3.jsonl"),
         "ragtruth": jl(f"{ROOT}/data_ragtruth/test_qa.jsonl"),
         "halubench": jl(f"{ROOT}/data_halubench/test.jsonl"),
         "val3": jl(f"{ROOT}/data_v3/val.jsonl")}


def load(m, t):
    p = f"{ROOT}/output/eval_{m}_on_{t}.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return [x["margin"] for x in d["preds"]] if "preds" in d else None


def bal_acc(margins, gold, thr=0.0):
    acc = []
    for lab in (True, False):
        ii = [i for i, g in enumerate(gold) if g == lab]
        acc.append(sum((margins[i] > thr) == lab for i in ii) / len(ii))
    return sum(acc) / 2


def best_thr(margins, gold):
    cands = sorted(set(round(m, 3) for m in margins))
    return max(cands, key=lambda t: bal_acc(margins, gold, t))


def main():
    gold = {t: [r["completion"] == H for r in rows] for t, rows in TESTS.items()}
    types = [r.get("type") for r in TESTS["test_v3"]]
    table = {}
    for m in MODELS:
        mt, mr, mv = load(m, "test_v3"), load(m, "ragtruth"), load(m, "val3")
        if mt is None:
            continue
        row = {}
        for k, v in SLICES.items():
            idx = [i for i, t in enumerate(types) if v is None or t in v]
            mm, gg = [mt[i] for i in idx], [gold["test_v3"][i] for i in idx]
            row[k] = bal_acc(mm, gg)
            row[k + "_auc"] = auroc([x for x, g in zip(mm, gg) if g],
                                    [x for x, g in zip(mm, gg) if not g])
        if mv is not None:
            thr = best_thr(mv, gold["val3"])
            row["thr"] = thr
            row["all_cal"] = bal_acc(mt, gold["test_v3"], thr)
        if mr is not None:
            g = gold["ragtruth"]
            row["rt"] = bal_acc(mr, g)
            row["rt_auc"] = auroc([x for x, y in zip(mr, g) if y], [x for x, y in zip(mr, g) if not y])
            if "thr" in row:
                row["rt_cal"] = bal_acc(mr, g, row["thr"])
        mh = load(m, "halubench")
        if mh is not None:
            g = gold["halubench"]
            ht = [r["type"] for r in TESTS["halubench"]]
            row["hb"] = bal_acc(mh, g)
            row["hb_auc"] = auroc([x for x, y in zip(mh, g) if y], [x for x, y in zip(mh, g) if not y])
            for sub in HB_SUBSETS:
                ii = [i for i, t in enumerate(ht) if t == sub]
                row["hb_" + sub] = auroc([mh[i] for i in ii if g[i]], [mh[i] for i in ii if not g[i]])
        table[m] = row

    cols = ["clean", "hard", "original", "all_auc", "rt", "rt_auc", "hb", "hb_auc"] + \
        ["hb_" + x for x in HB_SUBSETS]
    print(f"{'model':<8}" + "".join(f"{c[:10]:>11}" for c in cols))
    for m, row in table.items():
        print(f"{m:<8}" + "".join(f"{row[c]:>11.3f}" if c in row else f"{'-':>11}" for c in cols))

    seeds = [table[m] for m in ("v3", "v3s1", "v3s2") if m in table]
    if len(seeds) > 1:
        print(f"\nv3 over {len(seeds)} seeds (mean +- std):")
        for c in cols:
            vals = [r[c] for r in seeds if c in r]
            if len(vals) > 1:
                print(f"  {c:<10} {st.mean(vals):.3f} +- {st.stdev(vals):.3f}")
    json.dump(table, open(f"{ROOT}/analysis/final_table.json", "w"), indent=2)


if __name__ == "__main__":
    main()
