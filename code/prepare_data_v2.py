"""v2 data: remove the answer-style shortcut from MedHallu.

Diagnosis (analysis/answer_only_probe.py): in MedHallu every "Not
Hallucinated" answer is a human-written abstract conclusion and every
"Hallucinated" answer is LLM-written. A naive Bayes model that never sees
the question or knowledge gets 91% on the test split, so the 99.4% of the
v1 LoRA mostly measures authorship style, not grounding.

Fix: add SWAPPED-GT examples. Take the real (human-written) ground-truth
answer of the most similar OTHER question and put it under this question +
knowledge; gold = Hallucinated, because it is not supported by this
knowledge. Human style now appears under both labels, so style alone can no
longer decide.

Per source row we emit GT (Not H) plus ONE positive, chosen at random:
the original LLM hallucination or a swapped GT. This keeps classes 1:1.

Test files (from pqa_labeled, same rows as v1 test):
  test_v2.jsonl    GT + original hallucination + swapped GT, with "type"
  test_hard.jsonl  GT + swapped GT only: all answers human-written, so an
                   answer-style shortcut scores exactly 50% here.

Built offline from data/*.jsonl, so no internet needed. Writes data_v2/.
"""
import json, math, os, random, re, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from prepare_data import build_prompt

SRC = "/scratch/pp62/yf1199/data"
OUT = "/scratch/pp62/yf1199/data_v2"
SEED = 42
STOP = set("the a an of in and or to is are was were be for with on by as at does do "
           "did can what which how whether from that this than after among".split())


def parse(p):
    q = p.split("### Question:\n")[1].split("\n\n### Knowledge")[0]
    k = p.split("### Knowledge:\n")[1].split("\n\n### Answer")[0]
    a = p.split("### Answer:\n")[1].split("\n\n### Response")[0]
    return q, k, a


def load_rows(path):
    """Regroup the v1 two-examples-per-row files back into source rows."""
    rows = {}
    for line in open(path, encoding="utf-8"):
        ex = json.loads(line)
        q, k, a = parse(ex["prompt"])
        r = rows.setdefault(q + "\x00" + k[:200], {"q": q, "k": k,
                            "difficulty": ex["difficulty"]})
        if ex["completion"] == "Hallucinated":
            r["hall"] = a
            r["category"] = ex["category"]
        else:
            r["gt"] = a
    return [r for r in rows.values() if "gt" in r and "hall" in r]


def toks(s):
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 2}


def nearest_neighbours(rows):
    """For each row, the other row with the most IDF-weighted shared tokens
    in question+knowledge: a topically close but wrong ground truth answer
    is much harder to reject than a random one."""
    docs = [toks(r["q"]) | toks(r["k"][:600]) for r in rows]
    df = Counter(w for d in docs for w in d)
    n = len(docs)
    idf = {w: math.log(n / c) for w, c in df.items()}
    index = defaultdict(list)
    for i, d in enumerate(docs):
        for w in d:
            if df[w] <= 50:               # rare tokens only: keeps it fast
                index[w].append(i)
    nn = []
    for i, d in enumerate(docs):
        sc = Counter()
        for w in d:
            if df[w] <= 50:
                for j in index[w]:
                    if j != i:
                        sc[j] += idf[w]
        j = sc.most_common(1)[0][0] if sc else (i + 1) % n
        if rows[j]["gt"].strip() == rows[i]["gt"].strip():
            j = (i + 1) % n
        nn.append(j)
    return nn


def ex(r, answer, label, typ):
    return {"prompt": build_prompt(r["q"], r["k"], answer), "completion": label,
            "type": typ, "difficulty": r.get("difficulty"),
            "category": r.get("category") if typ == "hallucinated" else None}


def build_train(rows, rng):
    nn = nearest_neighbours(rows)
    out = []
    for i, r in enumerate(rows):
        out.append(ex(r, r["gt"], "Not Hallucinated", "gt"))
        if rng.random() < 0.5:
            out.append(ex(r, r["hall"], "Hallucinated", "hallucinated"))
        else:
            out.append(ex(r, rows[nn[i]]["gt"], "Hallucinated", "swapped_gt"))
    rng.shuffle(out)
    return out


def dump(exs, name):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        for e in exs:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    c = Counter(e["type"] for e in exs)
    print(f"{name}: {len(exs)}  {dict(c)}")


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    train = load_rows(os.path.join(SRC, "train.jsonl"))
    val = load_rows(os.path.join(SRC, "val.jsonl"))
    test = load_rows(os.path.join(SRC, "test.jsonl"))
    print(f"rows: train {len(train)} val {len(val)} test {len(test)}")

    dump(build_train(train, rng), "train.jsonl")
    dump(build_train(val, rng), "val.jsonl")

    nn = nearest_neighbours(test)
    full, hard = [], []
    for i, r in enumerate(test):
        g = ex(r, r["gt"], "Not Hallucinated", "gt")
        s = ex(r, test[nn[i]]["gt"], "Hallucinated", "swapped_gt")
        full += [g, ex(r, r["hall"], "Hallucinated", "hallucinated"), s]
        hard += [g, s]
    dump(full, "test_v2.jsonl")
    dump(hard, "test_hard.jsonl")
    # show one swapped pair for sanity
    print("\nQ:", test[0]["q"], "\nSWAPPED ANSWER FROM:", test[nn[0]]["q"])


if __name__ == "__main__":
    main()
