"""Cross-dataset test: RAGTruth QA (test split) in the MedHallu prompt format.

Why RAGTruth: every response, faithful or hallucinated, was written by an
LLM (GPT-3.5/4, Llama-2, Mistral) and labelled by human annotators, so the
MedHallu "human conclusion vs LLM text" cue does not exist here. A detector
that learned to check the answer against the knowledge should transfer; one
that learned MedHallu surface cues should not. Different domain (MS MARCO
web QA, not biomedical), so absolute numbers are not comparable to MedHallu.

Label: Hallucinated if the response has any evident_conflict or
baseless_info span. Only quality == "good" rows.
Input: data_ragtruth/test.parquet (wandb/RAGTruth-processed, MIT licence).
Output: data_ragtruth/test_qa.jsonl, with "type" = generating model.
"""
import json, os, sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from prepare_data import build_prompt
from paths import ROOT

D = f"{ROOT}/data_ragtruth"


def main():
    df = pd.read_parquet(os.path.join(D, "test.parquet"))
    df = df[(df.task_type == "QA") & (df.quality == "good")]
    out = []
    for _, r in df.iterrows():
        lab = r["hallucination_labels_processed"]
        hall = (lab["evident_conflict"] + lab["baseless_info"]) > 0
        out.append({"prompt": build_prompt(r["query"].strip(), r["context"].strip(),
                                           r["output"].strip()),
                    "completion": "Hallucinated" if hall else "Not Hallucinated",
                    "type": r["model"], "difficulty": None, "category": None})
    with open(os.path.join(D, "test_qa.jsonl"), "w", encoding="utf-8") as f:
        for e in out:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(len(out), "examples", Counter(e["completion"] for e in out))
    print(Counter((e["type"], e["completion"]) for e in out))


if __name__ == "__main__":
    main()
