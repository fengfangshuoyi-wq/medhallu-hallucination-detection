"""v5 step 2b (GPU, minutes): drop "not mentioned" examples whose label is doubtful.

A manual check of hard negatives (same abstract, source sentence removed)
found remaining sentences that restate the finding in other words, e.g.
"Neither individual student performance nor grouped scores differed" for
"PBL had no impact on knowledge scores". Word-overlap rules cannot catch
such paraphrases, and training on them would teach "supported in other
words -> not mentioned".

Each C example is scored once with the untuned verifier (same prompt as at
inference). If it says supported or contradicted with probability >= 0.5,
the C label is doubtful and the whole abstract (its A, B and C examples) is
dropped, keeping the classes balanced. This keeps examples the untuned model
already reads as "not mentioned", a bias accepted to avoid wrong labels.

Then rebuilds the training mixes (code/v5_prepare.py: mixes) and reruns the
shortcut probes. Report: analysis/v5_cf_filter.json
"""
import json, os, random, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import VERIFY_LETTERS, dump_jsonl, letter_probs, load_jsonl, load_model
from paths import MODEL, ROOT
from v5_prepare import SEED, mixes, probes

THRESHOLD = 0.5


def main():
    rows = load_jsonl(f"{ROOT}/data_v5/cf_train.jsonl") + load_jsonl(f"{ROOT}/data_v5/cf_val.jsonl")
    c_rows = [r for r in rows if r["completion"] == "C"]
    model, tok = load_model(MODEL)
    p = letter_probs(model, tok, [r["prompt"] for r in c_rows], VERIFY_LETTERS)
    del model
    bad, why = set(), Counter()
    for r, (ps, pc, pn) in zip(c_rows, p):
        r["zs"] = [ps, pc, pn]
        if ps >= THRESHOLD or pc >= THRESHOLD:
            bad.add(r["group"])
            why[(r["kind"], "supported" if ps >= pc else "contradicted")] += 1
    kept = [r for r in rows if r["group"] not in bad]
    print(f"C examples {len(c_rows)}; doubtful {len(bad)} {dict(why)}; rows {len(rows)} -> {len(kept)}", flush=True)
    dump_jsonl([r for r in kept if r["split"] == "train"], f"{ROOT}/data_v5/cf_train_filtered.jsonl")
    dump_jsonl([r for r in kept if r["split"] == "val"], f"{ROOT}/data_v5/cf_val_filtered.jsonl")
    rng = random.Random(SEED)
    report = {"c_examples": len(c_rows), "dropped_abstracts": len(bad),
              "dropped_by_kind": {f"{k}/{v}": n for (k, v), n in why.items()},
              "c_kinds_by_kept": dict(Counter(r["kind"] for r in kept if r["completion"] == "C")),
              "probes": probes(kept), "mixes": mixes(kept, rng)}
    with open(f"{ROOT}/analysis/v5_cf_filter.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report["probes"]["A_vs_C"], indent=2), flush=True)


if __name__ == "__main__":
    main()
