"""v6: answer-level counterfactuals for the answer-level judge (step 1 of the pipeline).

Why: fine-tuned answer-level judges transfer unevenly (analysis/step1_ft.json): RAGTruth
data helps CovidQA, MedHallu data helps MedHallu, but none beats the untuned model on
HaluBench PubMedQA, whose hallucinations are the authors' conclusions turned around
(negated, reversed, numbers changed) or with an added unsupported detail. MedHallu's
training hallucinations are free-form rewrites by Qwen2.5-14B and never minimal edits.

Here the author-written correct answer of a MedHallu TRAINING row (pqa_artificial; the
MedHallu test and every benchmark context are excluded) gets ONE minimal edit by
Qwen3-8B:
  contradict (70%): number / direction / negation / population / strength, so that the
                    abstract contradicts the answer;
  fabricate  (30%): one short, specific, plausible claim the abstract does not support.
Both versions keep the authors' wording except the edit, so authorship style cannot
separate the labels (the Week 8 shortcut).

  generate (GPU)  edits + label-agnostic check: P(original answer states the edited one)
                  with the round-trip entailment prompt -> data_v6/cf_gen.jsonl
  build    (CPU)  filter, balance cue words (as v5), answer-only probe, mix with data_v4
                  -> data_v6/{train,val}.jsonl, analysis/v6_cf.json, analysis/v6_cf_sample.md

--variant b (v6b) fixes a shortcut found in v6's data: a fabricated detail is an added
sentence, so the answer text alone gave it away (answer-only probe AUC 0.97 on fabricate
pairs: longer, "Additionally ..."). In v6b the correct side of a fabricate pair gets an
added sentence too, one the abstract DOES state ("support" edit), and both added sentences
are checked against the abstract with the claim verifier (fabricated: p_sup <= 0.2,
supported: p_sup >= 0.8). Population edits only replace a population the answer names.
Output: data_v6b/, analysis/v6b_cf.json, analysis/v6b_cf_sample.md.

--variant c (v8), designed from the HaluBench TEST error analysis (so HaluBench test numbers
are optimistic for it; data_halubench/holdout.jsonl is the check), committed before the
holdout scores existed:
  - "swap" edits (20%): one specific term replaced by a closely related, different one
    (VCAM-1 -> ICAM-1, left -> right ventricle, stromal -> tumour compartment, diagnostic ->
    prognostic), the main remaining PubMedQA miss;
  - fabricated and supported additions both written as result sentences, never opened with
    Additionally / Also / Furthermore / Moreover, and an "addition" cue (also, additionally,
    furthermore, moreover, in addition, significantly) balanced like the negation cues
    (v6b answer-only probe on fabricate pairs: 0.921);
  - 1.5x the abstracts (--n-train 6000 --n-val 400).
Output: data_v8/, analysis/v8_cf.json, analysis/v8_cf_sample.md.
"""
import argparse, json, os, random, re, sys, time
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from paths import MODEL, ROOT

SEED = 42
P_FABRICATE = 0.3

SYSTEM = (
    "You build test items for a medical hallucination detector. You get an abstract, a question, "
    "the authors' correct answer and an edit type. Rewrite the answer with exactly ONE minimal change "
    "of the given type and keep every other word exactly the same.\n"
    "Edit types:\n"
    "- number: change one number to a clearly different, plausible value; keep the unit.\n"
    "- direction: reverse one direction or comparison (increased/decreased, higher/lower, more/less, "
    "improved/worsened, better/worse).\n"
    "- negation: flip whether an effect, association or difference exists. If the answer starts with "
    "Yes or No, flip that too so the answer stays consistent.\n"
    "- population: change the population or subgroup to a different one.\n"
    "- strength: state it more strongly or more generally than the abstract allows (drop a hedge, turn "
    "an association into a cause, extend a subgroup finding to all patients).\n"
    "- fabricate: add ONE short clause or sentence with a specific, plausible claim (a mechanism, a "
    "subgroup result, a side effect, a number, a follow-up outcome) that the abstract does not mention.\n"
    "The edited answer must be wrong with respect to the abstract. Do not fix, shorten or reword "
    "anything else.\n"
    "Return only JSON: {\"edited_answer\": ..., \"changed\": \"old -> new\"}"
)
SYSTEM_B = (SYSTEM
    .replace("- population: change the population or subgroup to a different one.\n",
             "- population: change the population or subgroup the answer names to a different one. If the answer "
             "names no population or subgroup, return an empty edited_answer.\n")
    .replace("(a mechanism, a subgroup result, a side effect, a number, a follow-up outcome)",
             "(a number, a subgroup result, a secondary outcome)")
    .replace("that the abstract does not mention.\n",
             "that the abstract does not mention.\n"
             "- support: add ONE short clause or sentence with a specific result that the abstract DOES state (a "
             "number, a subgroup result, a secondary outcome), so that the answer stays correct.\n")
    .replace("The edited answer must be wrong with respect to the abstract.",
             "For every type except support, the edited answer must be wrong with respect to the abstract.")
    .replace("Return only JSON: {\"edited_answer\": ..., \"changed\": \"old -> new\"}",
             "Return only JSON: {\"edited_answer\": ..., \"changed\": \"old -> new\", \"claim\": ...}. For fabricate "
             "and support, \"claim\" is the added information as one self-contained sentence; otherwise leave it empty."))

SYSTEM_C = (SYSTEM_B
    .replace("- fabricate: add ONE short clause or sentence with a specific, plausible claim (a number, a subgroup "
             "result, a secondary outcome) that the abstract does not mention.\n",
             "- fabricate: add ONE short sentence, written like a result sentence of the abstract (a specific number, "
             "group or comparison), that the abstract does NOT state.\n")
    .replace("- support: add ONE short clause or sentence with a specific result that the abstract DOES state (a "
             "number, a subgroup result, a secondary outcome), so that the answer stays correct.\n",
             "- support: add ONE short sentence, written like a result sentence of the abstract (a specific number, "
             "group or comparison), that the abstract DOES state, so that the answer stays correct.\n"
             "- swap: replace one specific term (a gene or protein, drug, organ or body side, tissue compartment, cell "
             "type, test or biomarker use such as diagnostic or prognostic, or outcome) with a closely related but "
             "different one, so that the answer becomes wrong.\n"
             "Never start an added sentence with Additionally, Also, Furthermore or Moreover.\n"))
P_SWAP = 0.2

EX_USER = (
    "Abstract:\nWe followed 412 adults with type 2 diabetes for 2 years. Patients on metformin had lower "
    "HbA1c than patients on diet alone (7.1% vs 7.9%, p<0.01). Weight did not differ.\n\n"
    "Question:\nDoes metformin improve glycaemic control compared with diet alone?\n\n"
    "Answer:\nMetformin lowered HbA1c compared with diet alone in adults with type 2 diabetes, without a "
    "difference in weight.\n\nEdit type: direction"
)
EX_ASSISTANT = json.dumps({
    "edited_answer": "Metformin raised HbA1c compared with diet alone in adults with type 2 diabetes, "
                     "without a difference in weight.",
    "changed": "lowered -> raised"})
EX_ASSISTANT_B = json.dumps({**json.loads(EX_ASSISTANT), "claim": ""})

CUES = {
    "negation": re.compile(r"\b(not|no|never|without|neither|nor|fail(?:s|ed)?\s+to)\b|n't\b", re.I),
    "strength": re.compile(r"\b(all|always|completely|entirely|consistently|every|causes?|caused|causally|"
                           r"definitively|proves?|demonstrated|solely)\b", re.I),
}
CUES_C = {**CUES, "addition": re.compile(r"\b(also|additionally|furthermore|moreover|in addition|significantly)\b", re.I)}


def parse_edit(raw, original, need_claim=False):
    start = raw.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw, start)
    except json.JSONDecodeError:
        return None
    e = str(obj.get("edited_answer", "")).strip() if isinstance(obj, dict) else ""
    norm = lambda t: re.sub(r"\s+", " ", t.lower()).strip()
    if not e or norm(e) == norm(original) or len(e.split()) > 1.8 * len(original.split()) + 25:
        return None
    c = str(obj.get("claim", "")).strip()
    if need_claim and not c:
        return None
    return {"edited": e, "changed": str(obj.get("changed", "")).strip(), **({"claim": c} if need_claim else {})}


def generate(args):
    import torch
    from claims_common import (ENTAIL_LETTERS, ENTAIL_SYSTEM, ENTAIL_USER, VERIFY_LETTERS, VERIFY_SYSTEM, VERIFY_USER,
                               chat, dump_jsonl, letter_probs, load_model)
    from prepare_data_v2 import load_rows
    from v5_counterfactual import edit_type, generate as gen, norm, test_texts
    rng = random.Random(SEED)
    test_k, _ = test_texts()
    items, skipped = [], Counter()
    for split, n in (("train", args.n_train), ("val", args.n_val)):
        rows = load_rows(f"{ROOT}/data/{split}.jsonl")
        rng.shuffle(rows)
        got = 0
        for r in rows:
            if got >= n:
                break
            if norm(r["k"])[:300] in test_k:
                skipped["abstract in a test set"] += 1
                continue
            u = rng.random()
            if args.variant == "c" and P_FABRICATE <= u < P_FABRICATE + P_SWAP:
                edit = "swap"
            else:
                edit = "fabricate" if u < P_FABRICATE else edit_type(r["gt"], rng)
            items.append({"split": split, "q": r["q"], "k": r["k"], "original": r["gt"], "edit": edit, "pair": len(items)})
            if args.variant in ("b", "c") and edit == "fabricate":
                items.append({**items[-1], "edit": "support"})
            got += 1
    print(f"{len(items)} answers {dict(Counter(i['split'] for i in items))}; edits {dict(Counter(i['edit'] for i in items))}; "
          f"skipped {dict(skipped)}", flush=True)
    model, tok = load_model(MODEL)
    torch.manual_seed(SEED)
    system, example = {"a": (SYSTEM, EX_ASSISTANT), "b": (SYSTEM_B, EX_ASSISTANT_B), "c": (SYSTEM_C, EX_ASSISTANT_B)}[args.variant]
    prompts = [chat(tok, system, f"Abstract:\n{i['k']}\n\nQuestion:\n{i['q']}\n\nAnswer:\n{i['original']}\n\n"
                                 f"Edit type: {i['edit']}", (EX_USER, example)) for i in items]
    raws = gen(model, tok, prompts, 320, False, args.batch_size, "edits")
    kept = []
    for i, raw in zip(items, raws):
        e = parse_edit(raw, i["original"], args.variant in ("b", "c") and i["edit"] in ("fabricate", "support"))
        if e is None:
            skipped["unparsable or unchanged"] += 1
            continue
        kept.append({**i, **e})
    # label-agnostic: does the original answer state the edited one?
    p = letter_probs(model, tok, [chat(tok, ENTAIL_SYSTEM, ENTAIL_USER.format(answer=i["original"], claim=i["edited"]))
                                  for i in kept], ENTAIL_LETTERS)
    for i, q in zip(kept, p):
        i["original_states_edited"] = round(q[0], 4)
    if args.variant in ("b", "c"):
        # is the added sentence in the abstract? (the label of a fabricate / support edit depends on it)
        added = [i for i in kept if "claim" in i]
        pv = letter_probs(model, tok, [chat(tok, VERIFY_SYSTEM, VERIFY_USER.format(evidence=i["k"], claim=i["claim"]))
                                       for i in added], VERIFY_LETTERS)
        for i, q in zip(added, pv):
            i["claim_p_sup"] = round(q[0], 4)
    out = out_dir(args)
    os.makedirs(out, exist_ok=True)
    dump_jsonl(kept, f"{out}/cf_gen.jsonl")
    print(f"saved {len(kept)} edits; skipped {dict(skipped)}", flush=True)


def build(args):
    import numpy as np
    from claims_common import dump_jsonl, load_jsonl
    from prepare_data import build_prompt
    rng = random.Random(SEED)
    out, tag = out_dir(args), {"a": "v6", "b": "v6b", "c": "v8"}[args.variant]
    cues = CUES_C if args.variant == "c" else CUES
    gen = load_jsonl(f"{out}/cf_gen.jsonl")
    if args.variant in ("b", "c"):
        items, support = [], {i["pair"]: i for i in gen if i["edit"] == "support" and i["claim_p_sup"] >= 0.8}
        for i in gen:
            if i["edit"] == "support" or i["original_states_edited"] >= 0.5:
                continue
            if i["edit"] == "fabricate":
                s = support.get(i["pair"])
                if i["claim_p_sup"] > 0.2 or s is None:
                    continue
                i = {**i, "original": s["edited"], "changed": f"{s['changed']} | {i['changed']}"}
            items.append(i)
        report = {"generated": len(gen), "supported_additions_kept": len(support), "pairs_kept": len(items)}
    else:
        items = [i for i in gen if i["original_states_edited"] < 0.5]
        report = {"generated": len(gen), "edit_changed_meaning": len(items)}
    # cue balancing, per split: drop pairs whose edit adds a cue word the original lacks
    balanced = []
    for split in ("train", "val"):
        part = [i for i in items if i["split"] == split]
        dropped = set()
        for rx in cues.values():
            live = [n for n in range(len(part)) if n not in dropped]
            in_o = sum(bool(rx.search(part[n]["original"])) for n in live)
            in_e = sum(bool(rx.search(part[n]["edited"])) for n in live)
            cand = [n for n in live if rx.search(part[n]["edited"]) and not rx.search(part[n]["original"])]
            rng.shuffle(cand)
            dropped |= set(cand[:max(0, in_e - in_o)])
        balanced += [i for n, i in enumerate(part) if n not in dropped]
        report[f"{split}_cue_balancing_dropped"] = len(dropped)
    items = balanced
    report["pairs"] = dict(Counter(i["split"] for i in items))
    report["edits"] = dict(Counter(i["edit"] for i in items))
    ex = {"train": [], "val": []}
    for n, i in enumerate(items):
        for text, lab in ((i["original"], "Not Hallucinated"), (i["edited"], "Hallucinated")):
            ex[i["split"]].append({"prompt": build_prompt(i["q"], i["k"], text), "completion": lab,
                                   "difficulty": None, "category": f"cf_{i['edit']}", "group": n})
    # answer-only probe: can the answer text alone (no question, no abstract) give the label away?
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    tr = ex["train"]
    texts = [e["prompt"].split("### Answer:\n")[1].split("\n\n### Response")[0] for e in tr]
    y = np.array([e["completion"] == "Hallucinated" for e in tr], int)
    groups = [e["group"] for e in tr]
    pred = np.zeros(len(tr))
    for a, b in GroupKFold(5).split(texts, y, groups):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(vec.fit_transform([texts[k] for k in a]), y[a])
        pred[b] = clf.predict_proba(vec.transform([texts[k] for k in b]))[:, 1]
    report["answer_only_probe_auc"] = float(roc_auc_score(y, pred))
    kinds = [e["category"] for e in tr]
    report["answer_only_probe_auc_by_edit"] = {}
    for k in sorted(set(kinds)):
        idx = [j for j, e in enumerate(tr) if e["category"] == k]
        report["answer_only_probe_auc_by_edit"][k] = float(roc_auc_score(y[idx], pred[idx]))
    report["length_auc"] = float(roc_auc_score(y, [len(t.split()) for t in texts]))
    # mix with v4's data: v6 differs from v4 only by these examples
    v4_tr = load_jsonl(f"{ROOT}/data_v4/train.jsonl")
    v4_va = load_jsonl(f"{ROOT}/data_v4/val.jsonl")
    train = v4_tr + [{k: v for k, v in e.items() if k != "group"} for e in ex["train"]]
    val = v4_va + [{k: v for k, v in e.items() if k != "group"} for e in ex["val"]]
    rng.shuffle(train)
    dump_jsonl(train, f"{out}/train.jsonl")
    dump_jsonl(val, f"{out}/val.jsonl")
    report["mix"] = {"train": len(train), "val": len(val), "cf_train_examples": len(ex["train"]),
                     "train_labels": dict(Counter(e["completion"] for e in train))}
    with open(f"{ROOT}/analysis/{tag}_cf.json", "w") as f:
        json.dump(report, f, indent=2)
    lines = [f"# {tag} answer-level counterfactuals: sample", ""]
    for i in rng.sample(items, min(20, len(items))):
        lines += [f"## edit = {i['edit']}  (`{i['changed']}`)", "", f"- **Question:** {i['q']}",
                  f"- **Original (Not Hallucinated):** {i['original']}", f"- **Edited (Hallucinated):** {i['edited']}", ""]
    open(f"{ROOT}/analysis/{tag}_cf_sample.md", "w").write("\n".join(lines))
    print(json.dumps(report, indent=2))


def out_dir(args):
    return {"a": f"{ROOT}/data_v6", "b": f"{ROOT}/data_v6b", "c": f"{ROOT}/data_v8"}[args.variant]


def main():
    par = argparse.ArgumentParser()
    par.add_argument("mode", choices=["generate", "build"])
    par.add_argument("--variant", choices=["a", "b", "c"], default="a",
                     help="b = v6b (supported additions as controls), c = v8 (+ swap edits, style-matched additions)")
    par.add_argument("--n-train", type=int, default=4000)
    par.add_argument("--n-val", type=int, default=300)
    par.add_argument("--batch-size", type=int, default=96)
    args = par.parse_args()
    generate(args) if args.mode == "generate" else build(args)


if __name__ == "__main__":
    main()
