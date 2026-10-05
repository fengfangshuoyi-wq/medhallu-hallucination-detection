"""Re-verify extracted claims with fine-tuned claim verifiers (LoRA adapters).

Loads the base model once and switches between adapters, so the 5 fold
models of the cross-validation can be applied to the same claims cheaply.

Two modes:
  --fold-val K       score data_claimver/fold{K}/val.jsonl with adapter K only
                     (out-of-fold estimate inside RAGTruth train)
  --claims FILE      score every claim of FILE with each adapter and store the
                     mean as p_ft = [sup, con, nm] (CV ensemble) plus per-fold
                     values, for use on the held-out test sets
"""
import argparse, os, sys, time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import (VERIFY_LETTERS, VERIFY_SYSTEM, VERIFY_USER, chat, dump_jsonl,
                           letter_probs, load_jsonl, load_model, parse, render_claim)
from paths import MODEL, ROOT


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--adapters", nargs="+", required=True)
    par.add_argument("--fold-val", type=int, default=None)
    par.add_argument("--claims", default=None)
    par.add_argument("--test", default=None)
    par.add_argument("--out", required=True)
    args = par.parse_args()
    t0 = time.time()
    model, tok = load_model(MODEL)
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapters[0], adapter_name="a0")
    for i, a in enumerate(args.adapters[1:], 1):
        model.load_adapter(a, adapter_name=f"a{i}")
    model.eval()

    if args.fold_val is not None:
        rows = load_jsonl(f"{ROOT}/data_claimver/fold{args.fold_val}/val.jsonl")
        model.set_adapter("a0")
        p = letter_probs(model, tok, [r["prompt"] for r in rows], VERIFY_LETTERS)
        for r, v in zip(rows, p):
            r["ft"] = v
            r.pop("prompt")
        dump_jsonl(rows, args.out)
        print(f"fold {args.fold_val}: {len(rows)} claims, {time.time() - t0:.0f}s")
        return

    rows = load_jsonl(args.test)
    recs = load_jsonl(args.claims)
    flat = [(r, c) for r in recs for c in r["claims"]]
    prompts = []
    for r, c in flat:
        _, k, _ = parse(rows[r["id"]]["prompt"])
        prompts.append(chat(tok, VERIFY_SYSTEM, VERIFY_USER.format(evidence=k, claim=render_claim(c))))
    per = []
    for i in range(len(args.adapters)):
        model.set_adapter(f"a{i}")
        per.append(letter_probs(model, tok, prompts, VERIFY_LETTERS))
        print(f"adapter {i}: {len(prompts)} claims, {time.time() - t0:.0f}s", flush=True)
    for j, (r, c) in enumerate(flat):
        vals = [p[j] for p in per]
        c["p_ft_folds"] = vals
        c["p_ft"] = [sum(v[x] for v in vals) / len(vals) for x in range(3)]
    dump_jsonl(recs, args.out)
    print(f"saved {args.out}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
