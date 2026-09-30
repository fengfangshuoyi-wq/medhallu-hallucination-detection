"""Summarise evaluate.py outputs on test_v3 into the metric slices.

Each slice pairs one Not-H type with one H type (1000 each), so slice
accuracy is balanced accuracy:
  clean     para_gt  vs para_hall    same author: the headline number
  hard      gt       vs swapped_gt   all human-written
  original  gt       vs hallucinated the v1 benchmark
"""
import glob, json, os, sys
from paths import ROOT

SLICES = {"clean": ("para_gt", "para_hall"),
          "hard": ("gt", "swapped_gt"),
          "original": ("gt", "hallucinated")}
TYPES = ["gt", "para_gt", "hallucinated", "para_hall", "swapped_gt"]


def main():
    files = sys.argv[1:] or sorted(glob.glob(f"{ROOT}/output/eval_*_on_test_v3.json"))
    head = f"{'model':<10}" + "".join(f"{t:>13}" for t in TYPES) + \
           "".join(f"{s:>10}" for s in SLICES)
    print(head)
    for f in files:
        bt = json.load(open(f))["by_type"]
        acc = {t: bt[t][0] / bt[t][1] for t in bt}
        name = os.path.basename(f).replace("eval_", "").replace("_on_test_v3.json", "")
        row = f"{name:<10}" + "".join(f"{acc.get(t, float('nan')):>13.3f}" for t in TYPES)
        for a, b in SLICES.values():
            row += f"{(acc[a] + acc[b]) / 2:>10.3f}"
        print(row)


if __name__ == "__main__":
    main()
