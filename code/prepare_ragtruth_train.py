"""RAGTruth QA train split in the project prompt format, with span labels.

Source for claim-level training data: every response is LLM-written and
human-annotated with hallucinated spans (text + type: Evident/Subtle
Conflict, Evident/Subtle Baseless Info). After claim extraction
(code/claims_run.py), code/claims_labels.py aligns claims to these spans.

Output: data_ragtruth/train_qa.jsonl with extra keys "spans" and "group"
(md5 of query + context: the ~6 responses to one prompt share a group, so
cross-validation folds never split them).
"""
import hashlib, json, os, sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from prepare_data import build_prompt
from paths import ROOT


def main():
    df = pd.read_parquet(f"{ROOT}/data_ragtruth/train.parquet")
    df = df[(df.task_type == "QA") & (df.quality == "good")]
    out = []
    for _, r in df.iterrows():
        spans = json.loads(r["hallucination_labels"]) if r["hallucination_labels"].strip() else []
        out.append({
            "prompt": build_prompt(r["query"].strip(), r["context"].strip(), r["output"].strip()),
            "completion": "Hallucinated" if spans else "Not Hallucinated",
            "type": r["model"],
            "spans": [{"text": s["text"], "label_type": s["label_type"]} for s in spans],
            "group": hashlib.md5((r["query"] + r["context"]).encode()).hexdigest(),
        })
    path = f"{ROOT}/data_ragtruth/train_qa.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for e in out:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(path, len(out), "answers,", sum(e["completion"] == "Hallucinated" for e in out), "hallucinated,",
          len({e["group"] for e in out}), "source prompts")


if __name__ == "__main__":
    main()
