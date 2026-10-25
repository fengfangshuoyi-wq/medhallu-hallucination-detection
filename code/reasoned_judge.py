"""Zero-shot answer-level judge that reasons before its verdict (an alternative step 1).

The untuned answer-level score (step 1) reads one token. Here Qwen3-8B first writes at
most 8 short lines checking the answer against the question and the evidence, then the
verdict letter is scored (A faithful / B hallucinated): the reason-then-score idea of the
numeric claims (step 5), applied to the whole answer. No training.

--samples k > 1 (self-consistency): k sampled reasonings (temperature 0.7, top-p 0.9) per answer;
P(B) is averaged over them, so the score is graded rather than saturated at +-20 log-odds
(greedy verdicts: |margin| > 10 for 96-97% of HaluBench answers).

Output: output/eval_reasoned_on_<tag>.json = {"preds": [{"margin": log P(B) - log P(A),
"work": ...} or null], ...}, aligned with the rows of the test file (rows not run: null),
so analysis scripts can read it like output/eval_base_on_<tag>.json.
"""
import argparse, json, math, os, sys, time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import chat, letter_probs, load_jsonl, load_model, parse
from paths import MODEL, ROOT
from v5_counterfactual import generate

SYSTEM = "You check whether an answer to a medical question is faithful to the evidence. Be brief."
USER = ("Question: {q}\n\nEvidence:\n{k}\n\nAnswer: {a}\n\n"
        "Is the answer hallucinated? It is hallucinated if it states anything that the evidence contradicts "
        "or does not support, or if it does not answer the question that was asked. Check the answer's main "
        "claims against the evidence in at most 8 short lines. Then finish with one line: "
        "Verdict: A (faithful) or B (hallucinated).")


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--test", required=True)
    par.add_argument("--types", nargs="*", default=None, help="only rows of these types (HaluBench subsets)")
    par.add_argument("--out", required=True)
    par.add_argument("--batch-size", type=int, default=48)
    par.add_argument("--max-new-tokens", type=int, default=320)
    par.add_argument("--samples", type=int, default=1, help="> 1: sampled reasonings, P(B) averaged")
    args = par.parse_args()
    rows = load_jsonl(args.test)
    idx = [i for i, r in enumerate(rows) if not args.types or r.get("type") in args.types]
    model, tok = load_model(MODEL)
    t0 = time.time()
    prompts = []
    for i in idx:
        q, k, a = parse(rows[i]["prompt"])
        prompts.append(chat(tok, SYSTEM, USER.format(q=q, k=k, a=a)))
    k = args.samples
    torch.manual_seed(0)
    work = generate(model, tok, prompts * k, args.max_new_tokens, k > 1, args.batch_size, "reason")
    work = [w.split("Verdict")[0].rstrip() for w in work]
    p = letter_probs(model, tok, [pr + w + "\nVerdict: " for pr, w in zip(prompts * k, work)], ["A", "B"])
    n = len(prompts)
    preds = [None] * len(rows)
    for j, i in enumerate(idx):
        if k == 1:
            pa, pb = max(p[j][0], 1e-9), max(p[j][1], 1e-9)
            preds[i] = {"margin": math.log(pb) - math.log(pa), "work": work[j][-500:]}
            continue
        pb = sum(p[s * n + j][1] / max(1e-9, p[s * n + j][0] + p[s * n + j][1]) for s in range(k)) / k
        pb = min(max(pb, 1e-6), 1 - 1e-6)
        preds[i] = {"margin": math.log(pb) - math.log(1 - pb), "work": work[j][-500:],
                    "votes": [round(p[s * n + j][1], 4) for s in range(k)]}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"n": len(idx), "types": args.types, "seconds": time.time() - t0, "preds": preds}, open(args.out, "w"))
    print(f"saved {args.out}: {len(idx)} answers, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
