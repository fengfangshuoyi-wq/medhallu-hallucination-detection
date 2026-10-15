"""Does the fine-tuned claim verifier (v5) read the evidence?

Verifiers: untuned Qwen3-8B (zero-shot), v5full, v5cf (one base, PEFT adapters;
zero-shot via disable_adapter). Score of a claim = log(P(B)+P(C)) - log P(A)
from the A/B/C letter logits of the verification prompt (unsupported log-odds).

1. Evidence swap (behaviour, label-free on real data):
   a) held-out counterfactual val abstracts (data_v5/cf_val_filtered.jsonl, never
      trained on): 3-class accuracy with the true evidence; then the A and B
      claims with another val abstract as evidence -> should become C.
   b) real MedHallu test claims (output/claims/full_test_v3.jsonl): P(supported)
      with the true evidence vs with another question's abstract. A verifier that
      reads the evidence should stop calling them supported.
2. LIME on 60 real MedHallu test claims (30 from correct, 30 from hallucinated
   answers): features = claim words + evidence words, 300 perturbations each
   (random word drops), LimeBase as in code/lime_explain.py. Reported: share of
   |weight| on evidence words, weight per claim word / per evidence word, the
   share of evidence weight on the evidence sentence that best matches the claim
   ("looks in the right place"), LIME R2.

Output: output/lime/v5_verifier.jsonl, analysis/v5_lime.json
"""
import argparse, json, os, random, re, sys, time

import numpy as np
import torch
from lime.lime_base import LimeBase

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import (VERIFY_LETTERS, VERIFY_SYSTEM, VERIFY_USER, chat, letter_probs, load_jsonl, load_model,
                           parse, render_claim)
from paths import MODEL, ROOT

ADAPTERS = {"v5full": f"{ROOT}/output/v5/lora_full/final", "v5cf": f"{ROOT}/output/v5/lora_cf/final"}
MODELS = ["zero-shot", "v5full", "v5cf"]
STOP = set("the a an of in and or to is are was were be been for with on by as at that this it its from".split())


def probs(model, tok, prompts, name):
    if name == "zero-shot":
        with model.disable_adapter():
            return np.array(letter_probs(model, tok, prompts, VERIFY_LETTERS))
    model.set_adapter(name)
    return np.array(letter_probs(model, tok, prompts, VERIFY_LETTERS))


def unsup(p):
    p = np.clip(p, 1e-7, 1)
    return np.log(p[:, 1] + p[:, 2]) - np.log(p[:, 0])


def sentences(t):
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", t) if s.strip()]


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--n-lime", type=int, default=60)
    par.add_argument("--samples", type=int, default=300)
    par.add_argument("--n-swap", type=int, default=600)
    args = par.parse_args()
    rng = random.Random(42)
    model, tok = load_model(MODEL)
    from peft import PeftModel
    names = list(ADAPTERS)
    model = PeftModel.from_pretrained(model, ADAPTERS[names[0]], adapter_name=names[0])
    for n in names[1:]:
        model.load_adapter(ADAPTERS[n], adapter_name=n)
    model.eval()
    report, t0 = {}, time.time()

    # 1a. counterfactual val
    val = load_jsonl(f"{ROOT}/data_v5/cf_val_filtered.jsonl")
    ev = sorted({r["evidence"] for r in val})
    lab = np.array(["ABC".index(r["completion"]) for r in val])
    swapped, swap_rows = [], []
    for r in val:
        if r["completion"] in "AB":
            other = rng.choice([e for e in ev if e != r["evidence"]])
            swapped.append(chat(tok, VERIFY_SYSTEM, VERIFY_USER.format(evidence=other, claim=r["claim"])))
            swap_rows.append(r["completion"])
    swap_rows = np.array(swap_rows)
    report["cf_val"] = {}
    for m in MODELS:
        p = probs(model, tok, [r["prompt"] for r in val], m)
        ps = probs(model, tok, swapped, m)
        report["cf_val"][m] = {
            "n": len(val), "acc_3class": float((p.argmax(1) == lab).mean()),
            "acc_by_label": {c: float((p.argmax(1) == lab)[lab == i].mean()) for i, c in enumerate("ABC")},
            "swap_n": len(swapped),
            "swap_pred_C_rate": float((ps.argmax(1) == 2).mean()),
            "swap_A_still_supported_rate": float((ps[swap_rows == "A"].argmax(1) == 0).mean()),
            "swap_B_still_contradicted_rate": float((ps[swap_rows == "B"].argmax(1) == 1).mean())}
    print("cf_val", json.dumps(report["cf_val"], indent=1), f"{time.time() - t0:.0f}s", flush=True)

    # 1b. real MedHallu test claims, evidence swapped to another question's abstract
    rows = load_jsonl(f"{ROOT}/data_v3/test_v3.jsonl")
    recs = load_jsonl(f"{ROOT}/output/claims/full_test_v3.jsonl")
    flat = [(r["id"], c) for r in recs for c in r["claims"]]
    rng.shuffle(flat)
    flat = flat[:args.n_swap]
    allk = sorted({parse(r["prompt"])[1] for r in rows})
    own, oth = [], []
    for i, c in flat:
        k = parse(rows[i]["prompt"])[1]
        cl = render_claim(c)
        own.append(chat(tok, VERIFY_SYSTEM, VERIFY_USER.format(evidence=k, claim=cl)))
        oth.append(chat(tok, VERIFY_SYSTEM, VERIFY_USER.format(evidence=rng.choice([x for x in allk if x != k]), claim=cl)))
    report["real_swap"] = {}
    for m in MODELS:
        po, ps = probs(model, tok, own, m), probs(model, tok, oth, m)
        sup = po.argmax(1) == 0
        report["real_swap"][m] = {
            "n": len(own), "supported_with_own_evidence": float(sup.mean()),
            "mean_p_sup_own": float(po[:, 0].mean()), "mean_p_sup_swapped": float(ps[:, 0].mean()),
            "of_supported_still_supported_after_swap": float((ps[sup].argmax(1) == 0).mean()) if sup.any() else None,
            "swapped_pred_C_rate": float((ps.argmax(1) == 2).mean())}
    print("real_swap", json.dumps(report["real_swap"], indent=1), f"{time.time() - t0:.0f}s", flush=True)

    # 2. LIME on real claims
    byans = {"Hallucinated": [], "Not Hallucinated": []}
    for r in recs:
        if r.get("type") in ("gt", "hallucinated") and r["claims"]:
            byans[r["gold"]].append(r)
    picks = []
    for g in byans:
        rng.shuffle(byans[g])
        picks += [(r["id"], rng.choice(r["claims"]), g) for r in byans[g][:args.n_lime // 2]]
    nrng = np.random.RandomState(0)
    lb = LimeBase(lambda d: np.sqrt(np.exp(-(d ** 2) / 25 ** 2)), random_state=0)
    os.makedirs(f"{ROOT}/output/lime", exist_ok=True)
    stats = {m: {"evidence_share": [], "per_word_ratio": [], "best_sentence_share": [], "r2": []} for m in MODELS}
    chance = []   # share of evidence words in the best sentence: what uniform weights would give
    with open(f"{ROOT}/output/lime/v5_verifier.jsonl", "w") as f:
        for n, (i, c, g) in enumerate(picks):
            k = parse(rows[i]["prompt"])[1]
            cw, kw = render_claim(c).split(), k.split()
            words, d = cw + kw, len(cw) + len(kw)
            # evidence word -> sentence index, and the sentence that best matches the claim
            sent_of = []
            for s_i, s in enumerate(sentences(k)):
                sent_of += [s_i] * len(s.split())
            sent_of += [sent_of[-1] if sent_of else 0] * (len(kw) - len(sent_of))
            cset = {w.lower().strip(".,;:()") for w in cw} - STOP
            ss = sentences(k)
            best = max(range(len(ss)), key=lambda j: len(cset & {w.lower().strip(".,;:()") for w in ss[j].split()})) if ss else 0
            chance.append(float(np.mean(np.array(sent_of[:len(kw)]) == best)))
            masks = np.ones((args.samples, d), dtype=int)
            for s in range(1, args.samples):
                masks[s, nrng.choice(d, nrng.randint(1, d), replace=False)] = 0
            prompts = [chat(tok, VERIFY_SYSTEM, VERIFY_USER.format(
                evidence=" ".join(w for w, keep in zip(kw, mk[len(cw):]) if keep),
                claim=" ".join(w for w, keep in zip(cw, mk[:len(cw)]) if keep))) for mk in masks]
            dist = 100 * (1 - masks.sum(1) / np.sqrt(masks.sum(1).clip(min=1) * d))
            for m in MODELS:
                sc = unsup(probs(model, tok, prompts, m))
                _, exp, r2, _ = lb.explain_instance_with_data(masks, sc[:, None], dist, 0, d, feature_selection="none")
                w = np.zeros(d)
                for j, v in exp:
                    w[j] = v
                a = np.abs(w)
                ev_w = a[len(cw):]
                stats[m]["evidence_share"].append(ev_w.sum() / max(a.sum(), 1e-12))
                stats[m]["per_word_ratio"].append(a[:len(cw)].mean() / max(ev_w.mean(), 1e-12))
                stats[m]["best_sentence_share"].append(
                    ev_w[np.array(sent_of[:len(kw)]) == best].sum() / max(ev_w.sum(), 1e-12))
                stats[m]["r2"].append(r2)
                f.write(json.dumps({"id": i, "answer_gold": g, "claim": c["claim"], "model": m, "score": float(sc[0]),
                                    "r2": float(r2), "n_claim_words": len(cw), "best_sentence": best,
                                    "words": words, "weights": [round(float(x), 5) for x in w]}) + "\n")
            f.flush()
            print(f"lime {n + 1}/{len(picks)} {time.time() - t0:.0f}s", flush=True)
    # share of evidence words in the best sentence (what an evidence-blind model would get by chance)
    report["lime"] = {m: {k: float(np.mean(v)) for k, v in s.items()} for m, s in stats.items()}
    report["lime_setup"] = {"claims": len(picks), "samples": args.samples,
                            "best_sentence_chance_share": float(np.mean(chance))}
    json.dump(report, open(f"{ROOT}/analysis/v5_lime.json", "w"), indent=2)
    print(json.dumps(report["lime"], indent=1), flush=True)


if __name__ == "__main__":
    main()
