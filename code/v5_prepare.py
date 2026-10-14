"""v5 step 2 (CPU): counterfactual examples, shortcut probes, training mixes.

Input: data_v5/cf_gen.jsonl (code/v5_counterfactual.py).

1. Keep an abstract only if the label-agnostic checks pass: both paraphrases
   keep the meaning of what they rewrite (entailment both ways), the edit
   really changed the meaning, and the source sentence states the faithful
   claim. A loose bound drops edits the source sentence still states.
2. Three examples per abstract, in the exact verification prompt:
     (own abstract,   paraphrased faithful claim) -> A
     (own abstract,   paraphrased false claim)    -> B
     (C evidence,     one of the two, alternating)-> C
   C evidence: the SAME abstract with the source sentence removed (hard
   negative: same topic and wording, finding gone) whenever no remaining
   sentence may restate it; otherwise a topically related other abstract
   (rank 3-20 by content-word overlap). The first version used other
   abstracts only and was solvable by word overlap alone (AUC 0.997; real
   RAGTruth "not mentioned" labels: 0.81).
   Cue balancing (balance_cues) first drops abstracts whose false claim adds
   a negation or strength word, until those words are equally frequent in
   A and B claims (claim-only A vs B AUC 0.646 -> 0.58).
3. Shortcut probes, written to analysis/v5_cf_probe.json:
   - claim-only: TF-IDF logistic regression on the claim text alone,
     5-fold grouped by abstract. A vs B near 50% means the edit left no
     wording trace the verifier could learn instead of reading evidence.
   - lexical overlap: share of the claim's content words / numbers found in
     the evidence, as a one-feature AUC. A high A-vs-B AUC means a copy
     detector would already solve it.
4. analysis/v5_cf_sample.md: 30 random abstracts for a manual check.
5. Training mixes for leave-one-dataset-out (data_v5/<mix>/{train,val}.jsonl):
     full   = RAGTruth claims (all) + medical counterfactuals
     cf     = medical counterfactuals only   (RAGTruth held out)
   The RAGTruth-only verifier already exists (MED-64 5-fold ensemble,
   output/claimver/), used as the "MedHallu held out" run.
   RAGTruth is balanced as in code/claims_labels.py (at most 1.5 A per B/C);
   one RAGTruth fold (fold 0 groups) is held out as validation for early
   stopping, together with the counterfactual val split.
"""
import argparse, hashlib, json, os, random, re, sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import VERIFY_SYSTEM, VERIFY_USER, chat, dump_jsonl, load_jsonl
from paths import MODEL, ROOT

SEED = 42
A_PER_BC = 1.5
STOP = set("the a an of in and or to is are was were be been for with on by as at that this "
           "it its from which there their they these those not no can may also than into "
           "patients study group groups compared".split())

CHECKS = {  # name: (key, op, threshold)
    "paraphrase keeps faithful claim": [("para_claim_fwd", ">=", 0.5), ("para_claim_back", ">=", 0.5)],
    "paraphrase keeps false claim": [("para_false_fwd", ">=", 0.5), ("para_false_back", ">=", 0.5)],
    "edit changed the meaning": [("claim_states_false", "<", 0.5)],
    "sentence states faithful claim": [("sent_states_claim", ">=", 0.5)],
    "sentence does not state false claim": [("sent_states_false", "<", 0.8)],
}


def words(t):
    return {w for w in re.findall(r"[a-z0-9.]+", t.lower()) if w not in STOP and len(w) > 2 or re.search(r"\d", w)}


def failed(i):
    for name, conds in CHECKS.items():
        for key, op, th in conds:
            v = i["checks"][key]
            if (op == ">=" and v < th) or (op == "<" and v >= th):
                return name
    return None


def gid(i):
    return hashlib.md5((i["q"] + i["k"][:200]).encode()).hexdigest()


def sentences(text):
    # same splitter as code/v5_counterfactual.py, so the source sentence is found exactly
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text) if s.strip()]


def nums(t):
    return set(re.findall(r"\d+(?:\.\d+)?", t))


def without_source(i, max_overlap=0.6):
    """The abstract minus the source sentence: same topic and wording, but the
    claim's finding is gone. None when another sentence may still state it
    (high word overlap with the claim or the source sentence, or the claim's
    numbers still appear) or too little text is left."""
    sents = sentences(i["k"])
    rest = [s for s in sents if s != i["sentence"].strip()]
    if len(rest) == len(sents) or len(rest) < 3:
        return None
    cw, sw = words(i["claim"]), words(i["sentence"])
    for s in rest:
        w = words(s)
        if len(cw & w) >= max_overlap * len(cw) or len(sw & w) >= max_overlap * len(sw):
            return None
    if nums(i["claim"]) & nums(" ".join(rest)) - {"1", "2", "3"}:
        return None
    return " ".join(rest)


def build(items, rng, tok):
    kw = [words(i["k"]) for i in items]
    ex = []
    for n, i in enumerate(items):
        claim_c = i["para_claim"] if n % 2 == 0 else i["para_false"]
        hard = without_source(i)
        if hard is not None:
            ev_c, how = hard, "same_abstract_minus_source"
        else:
            cw = words(claim_c)
            ranked = sorted((m for m in range(len(items)) if m != n), key=lambda m: -len(cw & kw[m]))
            ev_c, how = items[rng.choice(ranked[2:20])]["k"], "related"
        i["c_kind"], i["c_claim"] = how, "A" if n % 2 == 0 else "B"
        g = gid(i)
        for ev, claim, lab, kind in ((i["k"], i["para_claim"], "A", "faithful"),
                                     (i["k"], i["para_false"], "B", i["edit"]),
                                     (ev_c, claim_c, "C", how)):
            ex.append({"prompt": chat(tok, VERIFY_SYSTEM, VERIFY_USER.format(evidence=ev, claim=claim)),
                       "completion": lab, "group": g, "claim": claim, "evidence": ev,
                       "kind": kind, "source": "medcf", "split": i["split"]})
    return ex


def probes(ex):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    out = {}
    tr = [e for e in ex if e["split"] == "train"]
    for name, labs in (("A_vs_B", ("A", "B")), ("A_vs_C", ("A", "C")), ("B_vs_C", ("B", "C"))):
        sub = [e for e in tr if e["completion"] in labs]
        y = np.array([e["completion"] == labs[1] for e in sub], dtype=int)
        texts = [e["claim"] for e in sub]
        groups = [e["group"] for e in sub]
        pred = np.zeros(len(sub))
        for a, b in GroupKFold(5).split(texts, y, groups):
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            clf = LogisticRegression(C=1.0, max_iter=2000)
            clf.fit(vec.fit_transform([texts[k] for k in a]), y[a])
            pred[b] = clf.predict_proba(vec.transform([texts[k] for k in b]))[:, 1]
        ov = np.array([len(words(e["claim"]) & words(e["evidence"])) / max(1, len(words(e["claim"]))) for e in sub])
        num = np.array([_num_missing(e) for e in sub])
        lens = np.array([len(e["claim"].split()) for e in sub])
        out[name] = {"n": len(sub),
                     "claim_only_acc": float(((pred > 0.5) == y).mean()),
                     "claim_only_auc": float(roc_auc_score(y, pred)),
                     "overlap_auc": float(roc_auc_score(y, -ov)),
                     "number_missing_auc": float(roc_auc_score(y, num)),
                     "length_auc": float(roc_auc_score(y, lens))}
        if name == "A_vs_B":       # which edit types leave a wording trace
            kind_of = {e["group"]: e["kind"] for e in sub if e["completion"] == "B"}
            for k in sorted(set(kind_of.values())):
                idx = [j for j, e in enumerate(sub) if kind_of.get(e["group"]) == k]
                out[name].setdefault("claim_only_auc_by_edit", {})[k] = float(roc_auc_score(y[idx], pred[idx]))
        if name in ("A_vs_C", "B_vs_C"):   # overlap AUC per kind of C evidence
            for k in sorted({e["kind"] for e in sub if e["completion"] == "C"}):
                idx = [j for j, e in enumerate(sub) if e["completion"] != "C" or e["kind"] == k]
                out[name].setdefault("overlap_auc_by_c_kind", {})[k] = float(roc_auc_score(y[idx], -ov[idx]))
    # per edit type: how well does lexical overlap separate faithful from false?
    byedit = {}
    for e in tr:
        if e["completion"] == "B":
            byedit.setdefault(e["kind"], []).append(e)
    a_rows = {e["group"]: e for e in tr if e["completion"] == "A"}
    for kind, bs in sorted(byedit.items()):
        pairs = [(a_rows[b["group"]], b) for b in bs if b["group"] in a_rows]
        y = np.array([0] * len(pairs) + [1] * len(pairs))
        ov = [len(words(e["claim"]) & words(e["evidence"])) / max(1, len(words(e["claim"])))
              for e in [p[0] for p in pairs] + [p[1] for p in pairs]]
        out.setdefault("overlap_auc_by_edit", {})[kind] = {"n": len(pairs), "auc": float(roc_auc_score(y, -np.array(ov)))}
    return out


CUES = {  # words an edit tends to add; first version: claim-only AUC 0.69 (negation), 0.82 (strength)
    "negation": re.compile(r"\b(not|no|never|without|neither|nor|fail(?:s|ed)?\s+to)\b|n't\b", re.I),
    "strength": re.compile(r"\b(all|always|completely|entirely|consistently|every|causes?|caused|causally|"
                           r"definitively|proves?|demonstrated|solely)\b", re.I),
}


def balance_cues(items, rng):
    """Drop abstracts whose false claim carries a cue word that the faithful
    claim lacks, until each cue is equally frequent in A and B claims."""
    dropped = set()
    for name, rx in CUES.items():
        live = [i for n, i in enumerate(items) if n not in dropped]
        in_a = sum(bool(rx.search(i["para_claim"])) for i in live)
        in_b = sum(bool(rx.search(i["para_false"])) for i in live)
        cand = [n for n, i in enumerate(items) if n not in dropped
                and rx.search(i["para_false"]) and not rx.search(i["para_claim"])]
        rng.shuffle(cand)
        dropped |= set(cand[:max(0, in_b - in_a)])
    return [i for n, i in enumerate(items) if n not in dropped], len(dropped)


def _num_missing(e):
    nums = set(re.findall(r"\d+(?:\.\d+)?", e["claim"]))
    ev = set(re.findall(r"\d+(?:\.\d+)?", e["evidence"]))
    return len(nums - ev)


def sample_md(items, rng, path, n=30):
    pick = rng.sample(items, min(n, len(items)))
    lines = ["# v5 counterfactual claims: manual check sample", "",
             f"{len(pick)} random abstracts that passed the filters. For each: is the faithful claim supported, "
             "is the false claim clearly contradicted, and do the paraphrases keep the meaning?", ""]
    for n, i in enumerate(pick, 1):
        lines += [f"## {n}. edit = {i['edit']}", "",
                  f"- **Sentence:** {i['sentence']}",
                  f"- **Claim:** {i['claim']}",
                  f"- **False claim:** {i['false_claim']}  (`{i['changed']}`)",
                  f"- **Paraphrased claim (A):** {i['para_claim']}",
                  f"- **Paraphrased false claim (B):** {i['para_false']}",
                  f"- **C (not mentioned):** {'paraphrased claim' if i.get('c_claim') == 'A' else 'paraphrased false claim'} "
                  f"with {i.get('c_kind')}" + (f"; removed sentence = the source sentence above" if i.get('c_kind') == 'same_abstract_minus_source' else ""),
                  f"- checks: {json.dumps(i['checks'])}", ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))


def mixes(cf, rng):
    rt = load_jsonl(f"{ROOT}/data_claimver/all.jsonl")
    for e in rt:
        e["source"] = "ragtruth"
        for k in ("zs",):
            e.pop(k, None)

    def balance(items):
        bc = [e for e in items if e["completion"] != "A"]
        a = [e for e in items if e["completion"] == "A"]
        rng.shuffle(a)
        return bc + a[:int(A_PER_BC * len(bc))]

    rt_tr = balance([e for e in rt if e["fold"] != 0])
    rt_va = [e for e in rt if e["fold"] == 0]
    rt_va = rng.sample(rt_va, min(600, len(rt_va)))
    strip = lambda rows: [{k: v for k, v in e.items() if k != "evidence"} for e in rows]
    cf_tr = strip([e for e in cf if e["split"] == "train"])
    cf_va = strip([e for e in cf if e["split"] == "val"])
    out = {}
    for name, tr, va in (("full", rt_tr + cf_tr, rt_va + cf_va), ("cf", cf_tr, cf_va)):
        tr = list(tr)
        rng.shuffle(tr)
        d = f"{ROOT}/data_v5/{name}"
        dump_jsonl(tr, f"{d}/train.jsonl")
        dump_jsonl(va, f"{d}/val.jsonl")
        out[name] = {"train": len(tr), "val": len(va),
                     "train_labels": dict(Counter(e["completion"] for e in tr)),
                     "train_sources": dict(Counter(e["source"] for e in tr))}
        print(name, out[name])
    return out


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--gen", default=f"{ROOT}/data_v5/cf_gen.jsonl")
    par.add_argument("--no-mixes", action="store_true")
    args = par.parse_args()
    rng = random.Random(SEED)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)

    gen = load_jsonl(args.gen)
    why = Counter(failed(i) or "kept" for i in gen)
    items = [i for i in gen if failed(i) is None]
    print(f"{len(gen)} generated -> {len(items)} kept; {dict(why)}")
    balanced, n_cue = [], {}
    for split in ("train", "val"):
        b, n_cue[split] = balance_cues([i for i in items if i["split"] == split], rng)
        balanced += b
    items = balanced
    print(f"cue balancing dropped {n_cue}; kept by edit:", dict(Counter(i["edit"] for i in items)))

    ex = []
    for split in ("train", "val"):
        ex += build([i for i in items if i["split"] == split], rng, tok)
    print("C evidence kinds:", dict(Counter(e["kind"] for e in ex if e["completion"] == "C")))
    dump_jsonl([e for e in ex if e["split"] == "train"], f"{ROOT}/data_v5/cf_train.jsonl")
    dump_jsonl([e for e in ex if e["split"] == "val"], f"{ROOT}/data_v5/cf_val.jsonl")

    report = {"generated": len(gen), "filter": dict(why), "cue_balancing_dropped": n_cue,
              "kept_by_edit": dict(Counter(i["edit"] for i in items)),
              "c_evidence_kinds": dict(Counter(e["kind"] for e in ex if e["completion"] == "C")),
              "examples": {f"{s}_{l}": c for (s, l), c in Counter((e["split"], e["completion"]) for e in ex).items()},
              "probes": probes(ex)}
    sample_md(items, rng, f"{ROOT}/analysis/v5_cf_sample.md")
    if not args.no_mixes:
        report["mixes"] = mixes(ex, rng)
    with open(f"{ROOT}/analysis/v5_cf_probe.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report["probes"], indent=2))


if __name__ == "__main__":
    main()
