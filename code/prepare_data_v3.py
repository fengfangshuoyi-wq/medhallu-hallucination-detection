"""v3 data: decouple answer authorship from the label.

v1 (prepare_data.py): human answer -> Not H, LLM answer -> H. Style alone
  scores 91% (analysis/answer_only_probe.py).
v2 (prepare_data_v2.py): adds human answers under H (swapped GT), but every
  LLM-written answer is still H.
v3: paraphrase BOTH the GT and the hallucinated answer with one model
  (code/paraphrase.py, which never sees the knowledge), so every row gives a
  2x2 design where authorship is independent of the label:

                    human-written        Qwen-written
    Not H           gt                   para_gt
    H               swapped_gt           para_hall

  A style-only classifier is at chance on this set by construction.

Tests (all 1000 pqa_labeled rows) in test_v3.jsonl, with a "type" field:
  gt, para_gt, hallucinated, para_hall, swapped_gt
Metric slices (see code/report.py):
  clean     para_gt vs para_hall   same author, same paraphraser: pure
                                   hallucination detection, no style cue
  hard      gt vs swapped_gt       all human-written
  original  gt vs hallucinated     the v1 benchmark, for comparison
"""
import json, os, random, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from prepare_data_v2 import load_rows, nearest_neighbours, ex, SRC

PARA = "/scratch/pp62/yf1199/data_v3/paraphrases.jsonl"
OUT = os.environ.get("DATA_V3_OUT", "/scratch/pp62/yf1199/data_v3")
SEED = 42
BAD = ("rewritten", "statement:", "here is", "i cannot", "sure,")


def load_paraphrases():
    para = {}
    for line in open(PARA, encoding="utf-8"):
        d = json.loads(line)
        p, s = d["para"].strip(), d["src"]
        ratio = len(p.split()) / max(1, len(s.split()))
        # drop degenerate rewrites: empty, truncated, bloated or chatty ones
        if p and 0.5 <= ratio <= 2.0 and not p.lower().startswith(BAD):
            para[s] = p
    return para


def usable(rows, para):
    return [dict(r, pgt=para[r["gt"]], phall=para[r["hall"]])
            for r in rows if r["gt"] in para and r["hall"] in para]


def build_train(rows, rng):
    nn = nearest_neighbours(rows)
    out = []
    for i, r in enumerate(rows):
        out += [ex(r, r["gt"], "Not Hallucinated", "gt"),
                ex(r, r["pgt"], "Not Hallucinated", "para_gt"),
                ex(r, rows[nn[i]]["gt"], "Hallucinated", "swapped_gt"),
                ex(r, r["phall"], "Hallucinated", "para_hall")]
    rng.shuffle(out)
    return out


def dump(exs, name):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        for e in exs:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"{name}: {len(exs)}  {dict(Counter(e['type'] for e in exs))}")


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    para = load_paraphrases()
    print(f"{len(para)} usable paraphrases")
    splits = {s: usable(load_rows(os.path.join(SRC, f"{s}.jsonl")), para)
              for s in ("train", "val", "test")}
    for s, rows in splits.items():
        print(f"{s}: {len(rows)} rows with both paraphrases")

    dump(build_train(splits["train"], rng), "train.jsonl")
    dump(build_train(splits["val"], rng), "val.jsonl")

    test = splits["test"]
    nn = nearest_neighbours(test)
    out = []
    for i, r in enumerate(test):
        out += [ex(r, r["gt"], "Not Hallucinated", "gt"),
                ex(r, r["pgt"], "Not Hallucinated", "para_gt"),
                ex(r, r["hall"], "Hallucinated", "hallucinated"),
                ex(r, r["phall"], "Hallucinated", "para_hall"),
                ex(r, test[nn[i]]["gt"], "Hallucinated", "swapped_gt")]
    dump(out, "test_v3.jsonl")
    # the style-free slice on its own, for the answer-only probe
    dump([e for e in out if e["type"] in ("para_gt", "para_hall")], "test_clean.jsonl")

    for r in test[:3]:
        print("\nGT   :", r["gt"][:250], "\nP-GT :", r["pgt"][:250])
        print("HALL :", r["hall"][:250], "\nP-HAL:", r["phall"][:250])


if __name__ == "__main__":
    main()
