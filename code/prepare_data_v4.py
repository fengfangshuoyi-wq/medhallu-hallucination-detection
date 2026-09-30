"""v4 data: MedHallu-v3 (style-debiased) + RAGTruth train.

Round 3 showed MedHallu alone has hit its ceiling: more MedHallu data
improved in-domain slices but hurt transfer (v3full). RAGTruth responses are
all LLM-written and human-labelled, across QA / summarisation / data-to-
text, so they add hallucination types MedHallu lacks, without a style cue.

  data_v4/     MedHallu v3full train (first 8000, already shuffled)
               + RAGTruth train (all tasks, minus a 5% validation split)
  data_v4rt/   RAGTruth train only -- ablation: what does MedHallu add?

RAGTruth has ~6 responses (one per generator) per source prompt, so the
val split is by source (query + context), not by response, to avoid leaking.
Validation for both: data_v3/val.jsonl (1200) + RAGTruth val.
"""
import hashlib, json, os, random, sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from prepare_data import build_prompt
from paths import ROOT

R = ROOT
MED_TRAIN = f"{R}/data_v3full/train.jsonl"
MED_VAL = f"{R}/data_v3/val.jsonl"
N_MED = 8000
VAL_FRAC = 0.05
SEED = 42


def rt_examples():
    df = pd.read_parquet(f"{R}/data_ragtruth/train.parquet")
    df = df[df.quality == "good"]
    tr, va = [], []
    for _, r in df.iterrows():
        lab = r["hallucination_labels_processed"]
        hall = (lab["evident_conflict"] + lab["baseless_info"]) > 0
        e = {"prompt": build_prompt(r["query"].strip(), r["context"].strip(), r["output"].strip()),
             "completion": "Hallucinated" if hall else "Not Hallucinated",
             "type": "rt_" + r["task_type"], "difficulty": None, "category": None}
        key = int(hashlib.md5((r["query"] + r["context"]).encode()).hexdigest(), 16)
        (va if key % 1000 < VAL_FRAC * 1000 else tr).append(e)
    return tr, va


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def dump(exs, d, name):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), "w", encoding="utf-8") as f:
        for e in exs:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    c = Counter(e["completion"] for e in exs)
    print(f"{d}/{name}: {len(exs)}  H={c['Hallucinated']}  types={dict(Counter(e['type'] for e in exs))}")


def main():
    rng = random.Random(SEED)
    rt_tr, rt_va = rt_examples()
    med_tr, med_va = load(MED_TRAIN)[:N_MED], load(MED_VAL)

    tr = med_tr + rt_tr
    rng.shuffle(tr)
    dump(tr, f"{R}/data_v4", "train.jsonl")
    dump(med_va + rt_va, f"{R}/data_v4", "val.jsonl")

    rng.shuffle(rt_tr)
    dump(rt_tr, f"{R}/data_v4rt", "train.jsonl")
    dump(med_va + rt_va, f"{R}/data_v4rt", "val.jsonl")


if __name__ == "__main__":
    main()
