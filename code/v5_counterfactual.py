"""v5 step 1: medical counterfactual claims for the claim verifier.

Why: the MED-64 verifier was fine-tuned on RAGTruth claims only and got
worse on unseen data. v5 adds medical claims built so that the label can
only be read from the evidence:

  same evidence, faithful claim        -> A (supported)
  same evidence, one fact changed      -> B (contradicted)
  other abstract, same claim           -> C (not mentioned)   [pairing: v5_prepare.py]

Source: MedHallu pqa_artificial abstracts (data/train.jsonl and data/val.jsonl).
pqa_labeled (the MedHallu test set) is never used, and abstracts or
sentences that also occur in any test set are dropped.

Per abstract, with Qwen3-8B:
  1. pick one result sentence (heuristic, no model);
  2. write a self-contained claim from it and a minimally edited false
     version; the edit type (number / direction / population / negation /
     strength) is assigned up front, so the mix is controlled;
  3. paraphrase BOTH versions with the same prompt and the same sampling,
     so wording left over from the edit cannot give the label away
     (same idea as v3, analysis/FINDINGS.md);
  4. score label-agnostic checks with the round-trip entailment prompt:
     does the paraphrase keep the meaning, did the edit change it, does the
     source sentence entail the faithful claim. Only scores are stored here;
     thresholds are applied in v5_prepare.py so they can be changed without
     a GPU.

Output: data_v5/cf_gen.jsonl, one row per abstract.
"""
import argparse, json, os, random, re, sys, time
from collections import Counter

import torch

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import (ENTAIL_LETTERS, ENTAIL_SYSTEM, ENTAIL_USER, chat, dump_jsonl,
                           letter_probs, load_jsonl, load_model, parse)
from prepare_data_v2 import load_rows
from paraphrase import SYSTEM as PARA_SYSTEM
from paths import MODEL, ROOT

SEED = 42
EDITS = ["number", "direction", "population", "negation", "strength"]

CF_SYSTEM = (
    "You build test items for a biomedical claim checker. You get an abstract, one sentence "
    "from it and an edit type.\n"
    "1. \"claim\": restate what the sentence says as ONE self-contained claim of at most 40 words. "
    "Replace vague references (\"these patients\", \"the intervention\", \"group A\") with what they "
    "refer to, using the abstract. Keep numbers, units, populations, time frames and hedges. "
    "Do not add anything the sentence does not say.\n"
    "2. \"false_claim\": copy the claim and change exactly ONE fact, of the given edit type, so "
    "that the abstract clearly contradicts it. Keep every other word the same.\n"
    "Edit types:\n"
    "- number: change one number to a clearly different, plausible value; keep the unit.\n"
    "- direction: reverse one direction or comparison (increased/decreased, higher/lower, "
    "more/less, improved/worsened, better/worse).\n"
    "- population: change the population or subgroup to a different one (e.g. children/adults, "
    "women/men, smokers/non-smokers).\n"
    "- negation: flip whether an effect, association or difference exists.\n"
    "- strength: state it more strongly or more generally than the abstract allows (drop a hedge, "
    "turn an association into a cause, or extend a subgroup finding to all patients).\n"
    "3. \"changed\": the edit as \"old -> new\".\n"
    "Return only JSON: {\"claim\": ..., \"false_claim\": ..., \"changed\": ...}"
)
CF_EXAMPLE_USER = (
    "Abstract:\nWe followed 412 adults with type 2 diabetes for 2 years. Patients on metformin had "
    "lower HbA1c than patients on diet alone (7.1% vs 7.9%, p<0.01). Weight did not differ.\n\n"
    "Sentence:\nPatients on metformin had lower HbA1c than patients on diet alone (7.1% vs 7.9%, p<0.01).\n\n"
    "Edit type: direction"
)
CF_EXAMPLE_ASSISTANT = json.dumps({
    "claim": "Adults with type 2 diabetes on metformin had lower HbA1c than those on diet alone "
             "(7.1% vs 7.9%) over 2 years.",
    "false_claim": "Adults with type 2 diabetes on metformin had higher HbA1c than those on diet alone "
                   "(7.1% vs 7.9%) over 2 years.",
    "changed": "lower -> higher"})

RESULT = re.compile(r"\b(increas|decreas|reduc|higher|lower|improv|worse|associat|significan|"
                    r"correlat|predict|risk|compared|than|differ|odds|ratio|rate|effect)\w*|%", re.I)
AIM = re.compile(r"^(to |we aimed|the aim|the purpose|the objective|this study|objective|purpose|"
                 r"methods?\b|(main )?outcome measures?|design\b|setting\b|participants\b|interventions?\b|"
                 r"we (conducted|performed|studied|enrolled|recruited|retrospectively|prospectively))",
                 re.I)
DIRECTION = re.compile(r"\b(increas|decreas|reduc|higher|lower|improv|worse|better|more|less|fewer|greater)\w*", re.I)


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text) if s.strip()]


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def pick(k, rng):
    """One result sentence of 10-50 words; None if the abstract has none."""
    cands = [s for s in sentences(k) if 10 <= len(s.split()) <= 50 and RESULT.search(s) and not AIM.match(s)]
    return rng.choice(cands) if cands else None


def edit_type(s, rng):
    ok = ["population", "negation", "strength"]
    # number and direction edits are the commonest real errors; weight them x2 when possible
    if re.search(r"\d", s):
        ok += ["number"] * 2
    if DIRECTION.search(s):
        ok += ["direction"] * 2
    return rng.choice(ok)


def test_texts():
    """Knowledge passages and their sentences from every test set."""
    ks = set()
    for path in (f"{ROOT}/data/test.jsonl", f"{ROOT}/data_v3/test_v3.jsonl", f"{ROOT}/data_halubench/test.jsonl",
                 f"{ROOT}/data_ragtruth/test_qa.jsonl"):
        for r in load_jsonl(path):
            ks.add(parse(r["prompt"])[1])
    return {norm(k)[:300] for k in ks}, {norm(s) for k in ks for s in sentences(k)}


def parse_json(raw):
    start = raw.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw, start)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    c, f = str(obj.get("claim", "")).strip(), str(obj.get("false_claim", "")).strip()
    if not c or not f or norm(c) == norm(f):
        return None
    return {"claim": c, "false_claim": f, "changed": str(obj.get("changed", "")).strip()}


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens, sample, batch_size, label):
    tok.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    t0 = time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        kw = dict(do_sample=True, temperature=0.7, top_p=0.9) if sample else dict(do_sample=False)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **kw)
        dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, o in zip(idx, dec):
            out[i] = o.replace("<think>", "").replace("</think>", "").strip()
        print(f"{label}: {b + len(idx)}/{len(prompts)}  {time.time() - t0:.0f}s", flush=True)
    return out


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--n-train", type=int, default=3000, help="abstracts from data/train.jsonl")
    par.add_argument("--n-val", type=int, default=300, help="abstracts from data/val.jsonl")
    par.add_argument("--batch-size", type=int, default=96)
    par.add_argument("--out", default=f"{ROOT}/data_v5/cf_gen.jsonl")
    par.add_argument("--dry-run", action="store_true", help="select sentences only, no model")
    args = par.parse_args()
    rng = random.Random(SEED)
    t0 = time.time()

    test_k, test_s = test_texts()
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
            s = pick(r["k"], rng)
            if s is None:
                skipped["no result sentence"] += 1
                continue
            if norm(s) in test_s:
                skipped["sentence in a test set"] += 1
                continue
            items.append({"split": split, "q": r["q"], "k": r["k"], "sentence": s, "edit": edit_type(s, rng)})
            got += 1
    print(f"{len(items)} abstracts {dict(Counter(i['split'] for i in items))}, skipped {dict(skipped)}, "
          f"edits {dict(Counter(i['edit'] for i in items))}", flush=True)
    if args.dry_run:
        for i in items[:8]:
            print(f"[{i['edit']}] {i['sentence']}")
        return

    model, tok = load_model(MODEL)
    torch.manual_seed(SEED)

    # 2. faithful claim + minimally edited false claim
    prompts = [chat(tok, CF_SYSTEM, f"Abstract:\n{i['k']}\n\nSentence:\n{i['sentence']}\n\nEdit type: {i['edit']}",
                    example=(CF_EXAMPLE_USER, CF_EXAMPLE_ASSISTANT)) for i in items]
    raws = generate(model, tok, prompts, 256, False, args.batch_size, "claims")
    kept = []
    for i, raw in zip(items, raws):
        obj = parse_json(raw)
        if obj is None:
            skipped["unparsable generation"] += 1
            continue
        kept.append({**i, **obj})
    items = kept
    print(f"{len(items)} parsed", flush=True)

    # 3. paraphrase both versions with the same prompt and sampling
    texts = [t for i in items for t in (i["claim"], i["false_claim"])]
    paras = generate(model, tok, [chat(tok, PARA_SYSTEM, t) for t in texts], 120, True, args.batch_size, "paraphrase")
    for n, i in enumerate(items):
        i["para_claim"], i["para_false"] = paras[2 * n], paras[2 * n + 1]

    # 4. label-agnostic checks: P(text states claim)
    pairs = []
    for i in items:
        pairs += [(i["claim"], i["para_claim"]), (i["para_claim"], i["claim"]),
                  (i["false_claim"], i["para_false"]), (i["para_false"], i["false_claim"]),
                  (i["claim"], i["false_claim"]), (i["sentence"], i["claim"]), (i["sentence"], i["false_claim"])]
    p = letter_probs(model, tok, [chat(tok, ENTAIL_SYSTEM, ENTAIL_USER.format(answer=a, claim=c)) for a, c in pairs],
                     ENTAIL_LETTERS)
    keys = ["para_claim_fwd", "para_claim_back", "para_false_fwd", "para_false_back",
            "claim_states_false", "sent_states_claim", "sent_states_false"]
    for n, i in enumerate(items):
        i["checks"] = {k: round(p[7 * n + j][0], 4) for j, k in enumerate(keys)}

    dump_jsonl(items, args.out)
    print(f"saved {len(items)} to {args.out}; skipped {dict(skipped)}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
