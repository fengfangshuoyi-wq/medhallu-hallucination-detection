"""Claim-level training labels from RAGTruth spans, split into 5 grouped folds.

RAGTruth marks hallucinated spans in each response. A claim extracted from
that response (code/claims_run.py) is aligned to the spans by content-word
overlap:

  overlaps a "Conflict" span        -> B  (contradicted)
  overlaps a "Baseless Info" span   -> C  (not mentioned)
  from a response with no spans     -> A  (supported)
  partial overlap, or no overlap inside a hallucinated response -> dropped
     (the annotation does not say which way such a claim goes)

Examples are written in the exact verification prompt used at inference, so
the fine-tuned verifier is a drop-in replacement for the zero-shot one.

Folds: 5-fold cross-validation grouped by source prompt (query + context),
so the ~6 responses to one prompt never sit on both sides. Fold k uses
fold k as validation and the other four as training; every source prompt is
validated exactly once over the five runs.

Output: data_claimver/fold{k}/{train,val}.jsonl and data_claimver/all.jsonl
"""
import glob, json, os, random, re, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import VERIFY_SYSTEM, VERIFY_USER, chat, load_jsonl, parse, render_claim
from paths import MODEL, ROOT

K = 5
SEED = 42
HIT, MISS = 0.5, 0.2          # overlap >= HIT: aligned; < MISS: unrelated; between: dropped
A_PER_BC = 1.5                # keep at most 1.5 supported claims per hallucinated claim
STOP = set("the a an of in and or to is are was were be been for with on by as at that this "
           "it its from which there their they these those not no can may also than into "
           "based passages passage provided information".split())


def words(t):
    return {w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP and len(w) > 2}


def overlap(claim, span):
    c, s = words(claim), words(span)
    if not c or not s:
        return 0.0
    inter = len(c & s)
    return max(inter / len(s), inter / len(c))


def label_claims(row, rec):
    out = []
    for c in rec["claims"]:
        if not row["spans"]:
            out.append((c, "A"))
            continue
        best, kind = 0.0, None
        for sp in row["spans"]:
            o = overlap(c["claim"], sp["text"])
            if o > best:
                best, kind = o, sp["label_type"]
        if best >= HIT:
            out.append((c, "B" if "Conflict" in kind else "C"))
        # else: unrelated or ambiguous claim inside a hallucinated answer -> drop
    return out


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = load_jsonl(f"{ROOT}/data_ragtruth/train_qa.jsonl")
    recs = [r for f in sorted(glob.glob(f"{ROOT}/output/claims/rttrain_*.jsonl")) for r in load_jsonl(f)]
    print(f"{len(recs)} answers with claims")

    ex = []
    for rec in recs:
        row = rows[rec["id"]]
        _, k, _ = parse(row["prompt"])
        for c, lab in label_claims(row, rec):
            ex.append({"prompt": chat(tok, VERIFY_SYSTEM, VERIFY_USER.format(evidence=k, claim=render_claim(c))),
                       "completion": lab, "group": row["group"], "answer_id": rec["id"],
                       "claim": c["claim"], "zs": [c["p_sup"], c["p_con"], c["p_nm"]]})
    print("aligned claims:", Counter(e["completion"] for e in ex))

    rng = random.Random(SEED)
    groups = sorted({e["group"] for e in ex})
    rng.shuffle(groups)
    fold = {g: i % K for i, g in enumerate(groups)}

    def balance(items):
        bc = [e for e in items if e["completion"] != "A"]
        a = [e for e in items if e["completion"] == "A"]
        rng.shuffle(a)
        out = bc + a[:int(A_PER_BC * len(bc))]
        rng.shuffle(out)
        return out

    base = f"{ROOT}/data_claimver"
    os.makedirs(base, exist_ok=True)
    with open(f"{base}/all.jsonl", "w") as f:
        for e in ex:
            f.write(json.dumps({**e, "fold": fold[e["group"]]}, ensure_ascii=False) + "\n")
    for k in range(K):
        d = f"{base}/fold{k}"
        os.makedirs(d, exist_ok=True)
        tr = balance([e for e in ex if fold[e["group"]] != k])
        va = [e for e in ex if fold[e["group"]] == k]           # validation keeps the true mix
        for name, items in (("train", tr), ("val", va)):
            with open(f"{d}/{name}.jsonl", "w") as f:
                for e in items:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"fold{k}: train {len(tr)} {dict(Counter(e['completion'] for e in tr))}  "
              f"val {len(va)} {dict(Counter(e['completion'] for e in va))}")


if __name__ == "__main__":
    main()
