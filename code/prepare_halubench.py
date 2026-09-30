"""Held-out transfer test: HaluBench (PatronusAI, CC-BY-NC-2.0), never trained on.

Subsets used: DROP, FinanceBench, covidQA, pubmedQA -- 250 PASS + 250 FAIL
each (seeded sample). Excluded:
  * RAGTruth subset: RAGTruth train is used for v4 training.
  * halueval: HotpotQA human answers vs ChatGPT answers, the same
    authorship artifact as MedHallu.
  * pubmedQA rows whose question appears in MedHallu (234/1000): same
    PubMed source, would leak.
FAIL -> Hallucinated, PASS -> Not Hallucinated. "type" = source subset.
Output: data_halubench/test.jsonl
"""
import json, os, re, sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from prepare_data import build_prompt

D = "/scratch/pp62/yf1199/data_halubench"
MED = "/scratch/pp62/yf1199/data"
SUBSETS = ["DROP", "FinanceBench", "covidQA", "pubmedQA"]
PER_LABEL = 250
SEED = 42


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def main():
    medq = set()
    for f in ("train", "val", "test"):
        for line in open(os.path.join(MED, f + ".jsonl"), encoding="utf-8"):
            p = json.loads(line)["prompt"]
            medq.add(norm(p.split("### Question:\n")[1].split("\n\n### Knowledge")[0]))

    h = pd.read_parquet(os.path.join(D, "test.parquet"))
    h = h[h.source_ds.isin(SUBSETS)]
    leak = (h.source_ds == "pubmedQA") & h.question.map(norm).isin(medq)
    print("dropped pubmedQA rows overlapping MedHallu:", int(leak.sum()))
    h = h[~leak]

    out = []
    for (src, lab), g in h.groupby(["source_ds", "label"]):
        for _, r in g.sample(min(PER_LABEL, len(g)), random_state=SEED).iterrows():
            out.append({"prompt": build_prompt(str(r.question).strip(), str(r.passage).strip(),
                                               str(r.answer).strip()),
                        "completion": "Hallucinated" if lab == "FAIL" else "Not Hallucinated",
                        "type": src, "difficulty": None, "category": None})
    with open(os.path.join(D, "test.jsonl"), "w", encoding="utf-8") as f:
        for e in out:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(len(out), Counter((e["type"], e["completion"]) for e in out))


if __name__ == "__main__":
    main()
