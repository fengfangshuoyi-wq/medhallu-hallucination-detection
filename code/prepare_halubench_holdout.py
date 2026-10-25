"""Untouched confirmation set: the HaluBench CovidQA / PubMedQA rows that are NOT in
data_halubench/test.jsonl (that file samples 250 PASS + 250 FAIL per subset), with the same
exclusion as prepare_halubench.py (PubMedQA questions that appear in MedHallu). Made on
2026-10-25 after the step-1 experiments, to confirm the chosen configurations once on data
no analysis has looked at. Output: data_halubench/holdout.jsonl (same format as test.jsonl).
"""
import json, os, sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from prepare_data import build_prompt
from prepare_halubench import D, MED, norm
from paths import ROOT


def main():
    medq = set()
    for f in ("train", "val", "test"):
        for line in open(os.path.join(MED, f + ".jsonl"), encoding="utf-8"):
            p = json.loads(line)["prompt"]
            medq.add(norm(p.split("### Question:\n")[1].split("\n\n### Knowledge")[0]))
    used = {json.loads(l)["prompt"] for l in open(os.path.join(D, "test.jsonl"), encoding="utf-8")}
    h = pd.read_parquet(os.path.join(D, "test.parquet"))
    h = h[h.source_ds.isin(["covidQA", "pubmedQA"])]
    leak = (h.source_ds == "pubmedQA") & h.question.map(norm).isin(medq)
    h = h[~leak]
    out, skipped = [], Counter()
    for _, r in h.iterrows():
        prompt = build_prompt(str(r.question).strip(), str(r.passage).strip(), str(r.answer).strip())
        if prompt in used:
            skipped["in test.jsonl"] += 1
            continue
        out.append({"prompt": prompt, "completion": "Hallucinated" if r.label == "FAIL" else "Not Hallucinated",
                    "type": r.source_ds, "difficulty": None, "category": None})
    with open(os.path.join(D, "holdout.jsonl"), "w", encoding="utf-8") as f:
        for e in out:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"dropped MedHallu overlap {int(leak.sum())}, {dict(skipped)}; holdout {len(out)}:",
          dict(Counter((e["type"], e["completion"]) for e in out)))


if __name__ == "__main__":
    main()
