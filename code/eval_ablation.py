"""Probe whether the detector actually reads the knowledge.

Runs the same test rows under several prompt perturbations:

  normal           original prompt
  no_context       question and knowledge blanked; answer only
  shuffled_know    knowledge taken from a different test question
  swapped_gt       a *real* ground-truth answer from another question, put
                   under this question + knowledge. It is unsupported by the
                   knowledge, so gold = Hallucinated. A model that detects
                   "LLM-written style" rather than support will call it
                   Not Hallucinated.

A detector that uses the knowledge should drop to ~50% on no_context and do
well on swapped_gt. A style/length shortcut shows the opposite.
"""
import argparse, json, os, random, sys
from collections import defaultdict

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from prepare_data import build_prompt
from evaluate import LABELS, POSITIVE, label_scores, load_jsonl, metrics


def parse(p):
    q = p.split("### Question:\n")[1].split("\n\n### Knowledge")[0]
    k = p.split("### Knowledge:\n")[1].split("\n\n### Answer")[0]
    a = p.split("### Answer:\n")[1].split("\n\n### Response")[0]
    return q, k, a


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--model", default="/scratch/pp62/models/Qwen3-8B")
    par.add_argument("--adapter", default="/scratch/pp62/yf1199/output/qwen3-8b-lora/final")
    par.add_argument("--test", default="/scratch/pp62/yf1199/data/test.jsonl")
    par.add_argument("--out", required=True)
    par.add_argument("--limit", type=int, default=400)
    par.add_argument("--base-only", action="store_true")
    par.add_argument("--precision", choices=["fp16", "bf16"], default="bf16")
    args = par.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map="auto", attn_implementation="sdpa")
    if not args.base_only:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    device = next(model.parameters()).device
    label_ids = [tok(l, add_special_tokens=False)["input_ids"] for l in LABELS]

    rows = load_jsonl(args.test)[:args.limit]
    parsed = [parse(r["prompt"]) for r in rows]
    rng = random.Random(0)
    n = len(rows)
    gt_rows = [i for i, r in enumerate(rows) if r["completion"] != POSITIVE]

    def other(i):
        # an index whose question differs from row i
        while True:
            j = rng.randrange(n)
            if parsed[j][0] != parsed[i][0]:
                return j

    conds = defaultdict(list)          # cond -> [(prompt, gold)]
    for i, (r, (q, k, a)) in enumerate(zip(rows, parsed)):
        g = r["completion"]
        conds["normal"].append((r["prompt"], g))
        conds["no_context"].append((build_prompt("", "", a), g))
        conds["shuffled_know"].append((build_prompt(q, parsed[other(i)][1], a), g))
    for i in gt_rows:
        q, k, _ = parsed[i]
        j = rng.choice([x for x in gt_rows if parsed[x][0] != q])
        conds["swapped_gt"].append((build_prompt(q, k, parsed[j][2]), POSITIVE))

    results = {}
    for name, items in conds.items():
        tp = fp = tn = fn = 0
        for prompt, gold in items:
            s = label_scores(model, tok, prompt, label_ids, device)
            pred = LABELS[int(s[1] > s[0])]
            ok = pred == gold
            if gold == POSITIVE:
                tp += ok; fn += not ok
            else:
                tn += ok; fp += not ok
        acc, prec, rec, f1 = metrics(tp, fp, tn, fn)
        pred_pos = (tp + fp) / max(1, len(items))
        results[name] = dict(n=len(items), acc=acc, f1=f1, tp=tp, fp=fp,
                             tn=tn, fn=fn, frac_pred_hallucinated=pred_pos)
        print(f"{name:14s} n={len(items):4d} acc={acc:.3f} f1={f1:.3f} "
              f"pred_H={pred_pos:.2f}  tp={tp} fp={fp} tn={tn} fn={fn}",
              flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"adapter": None if args.base_only else args.adapter,
               "test": args.test, "results": results},
              open(args.out, "w"), indent=2)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
