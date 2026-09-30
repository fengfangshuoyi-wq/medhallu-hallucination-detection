"""Build train / val / test jsonl for MedHallu hallucination detection.

Split design:
  train + val : MedHallu pqa_artificial (9000 rows -> 18000 examples)
  test        : MedHallu pqa_labeled   (1000 rows ->  2000 examples)

The two configs come from different sources (artificial is synthesised,
labeled is human-annotated), so testing on pqa_labeled measures
cross-distribution generalisation rather than same-split generalisation.

Each row yields TWO examples: the Ground Truth answer (label "Not
Hallucinated") and the Hallucinated Answer (label "Hallucinated"). The
dataset is therefore balanced by construction.

Run on the Gadi login node (needs internet). Writes to ./data/.
"""

import json
import os
import random

from datasets import load_dataset
from paths import ROOT

OUT_DIR = os.environ.get("DATA_DIR", f"{ROOT}/data")
VAL_ROWS = 900          # rows held out of pqa_artificial for validation
SEED = 42

INSTRUCTION = (
    "You are a medical fact-checker. Given a question, supporting knowledge, "
    "and an answer, determine if the answer is hallucinated (contradicts or "
    "fabricates information not supported by the knowledge). "
    "Reply with exactly one of: Hallucinated / Not Hallucinated."
)


def build_prompt(question, knowledge, answer):
    """Prompt format. Must be IDENTICAL in training and evaluation."""
    return (
        f"### Instruction:\n{INSTRUCTION}\n\n"
        f"### Question:\n{question}\n\n"
        f"### Knowledge:\n{knowledge}\n\n"
        f"### Answer:\n{answer}\n\n"
        f"### Response:\n"
    )


def row_to_examples(row):
    """One dataset row -> two labelled examples."""
    knowledge = " ".join(row["Knowledge"])
    out = []
    for answer, label in ((row["Ground Truth"], "Not Hallucinated"),
                          (row["Hallucinated Answer"], "Hallucinated")):
        out.append({
            "prompt": build_prompt(row["Question"], knowledge, answer),
            "completion": label,
            # kept for error analysis, not fed to the model
            "difficulty": row.get("Difficulty Level"),
            "category": row.get("Category of Hallucination"),
        })
    return out


def dump(examples, path):
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    n_hall = sum(1 for e in examples if e["completion"] == "Hallucinated")
    print(f"{path}: {len(examples)} examples "
          f"({n_hall} hallucinated / {len(examples) - n_hall} not)")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(SEED)

    art = load_dataset("UTAustin-AIHealth/MedHallu", "pqa_artificial")["train"]
    lab = load_dataset("UTAustin-AIHealth/MedHallu", "pqa_labeled")["train"]
    print(f"pqa_artificial: {len(art)} rows, pqa_labeled: {len(lab)} rows")

    # Split by ROW, not by example: the two examples generated from one row
    # share the same question and knowledge, so putting one in train and the
    # other in val would leak.
    idx = list(range(len(art)))
    rng.shuffle(idx)
    val_idx = set(idx[:VAL_ROWS])

    train_ex, val_ex = [], []
    for i, row in enumerate(art):
        (val_ex if i in val_idx else train_ex).extend(row_to_examples(row))

    test_ex = []
    for row in lab:
        test_ex.extend(row_to_examples(row))

    rng.shuffle(train_ex)
    rng.shuffle(val_ex)

    dump(train_ex, os.path.join(OUT_DIR, "train.jsonl"))
    dump(val_ex, os.path.join(OUT_DIR, "val.jsonl"))
    dump(test_ex, os.path.join(OUT_DIR, "test.jsonl"))


if __name__ == "__main__":
    main()
