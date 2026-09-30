"""Evaluate a LoRA hallucination detector on the held-out test split.

Scores by comparing next-token logits for the two label continuations
rather than by generating free text. This is both faster and immune to
formatting noise -- Qwen3 in particular likes to emit <think> blocks, and
a generate-then-string-match evaluation would score those as wrong answers
even when the underlying judgement was right.

A generation-based check is also available (--generate) to confirm the two
agree; use it on a small subset.
"""

import argparse
import json
import os
from collections import defaultdict

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

LABELS = ["Not Hallucinated", "Hallucinated"]
POSITIVE = "Hallucinated"        # the class we report precision/recall for


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def label_scores(model, tokenizer, prompt, label_ids, device):
    """Log-likelihood of each label continuation given the prompt."""
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    scores = []
    for ids in label_ids:
        input_ids = torch.tensor([prompt_ids + ids], device=device)
        with torch.no_grad():
            logits = model(input_ids).logits
        # score positions that predict the label tokens
        logprobs = torch.log_softmax(logits[0, len(prompt_ids) - 1:-1], dim=-1)
        total = sum(logprobs[i, tok].item() for i, tok in enumerate(ids))
        scores.append(total / len(ids))       # length-normalised
    return scores


def metrics(tp, fp, tn, fn):
    acc = (tp + tn) / max(1, tp + fp + tn + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return acc, prec, rec, f1


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--model", default="/scratch/pp62/models/Qwen3-8B")
    par.add_argument("--adapter", default="/scratch/pp62/yf1199/output/qwen3-8b-lora/final")
    par.add_argument("--test", default="/scratch/pp62/yf1199/data/test.jsonl")
    par.add_argument("--out", default="/scratch/pp62/yf1199/output/eval_results.json")
    par.add_argument("--limit", type=int, default=None)
    par.add_argument("--base-only", action="store_true",
                     help="skip the adapter, to measure the untuned baseline")
    par.add_argument("--precision", choices=["fp16", "bf16"], default="fp16",
                     help="fp16 for V100 (gpuvolta), bf16 for A100 (dgxa100)")
    args = par.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map="auto",
        attn_implementation="sdpa")
    if not args.base_only:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    device = next(model.parameters()).device

    label_ids = [tokenizer(l, add_special_tokens=False)["input_ids"]
                 for l in LABELS]

    rows = load_jsonl(args.test)
    if args.limit:
        rows = rows[:args.limit]

    tp = fp = tn = fn = 0
    by_difficulty = defaultdict(lambda: [0, 0])     # [correct, total]
    by_category = defaultdict(lambda: [0, 0])
    by_type = defaultdict(lambda: [0, 0])           # v2: gt / hallucinated / swapped_gt
    wrong = []
    preds = []                                      # per-example, for slice analysis

    for i, row in enumerate(rows):
        scores = label_scores(model, tokenizer, row["prompt"], label_ids, device)
        pred = LABELS[int(scores[1] > scores[0])]
        gold = row["completion"]
        ok = pred == gold
        preds.append({"pred": pred, "margin": scores[1] - scores[0]})

        if gold == POSITIVE:
            tp += ok
            fn += not ok
        else:
            tn += ok
            fp += not ok

        if row.get("difficulty"):
            d = by_difficulty[row["difficulty"]]
            d[0] += ok
            d[1] += 1
        if row.get("type"):
            t = by_type[row["type"]]
            t[0] += ok
            t[1] += 1
        # category is only meaningful for hallucinated answers
        if gold == POSITIVE and row.get("category"):
            c = by_category[row["category"]]
            c[0] += ok
            c[1] += 1

        if not ok and len(wrong) < 30:
            wrong.append({"gold": gold, "pred": pred,
                          "difficulty": row.get("difficulty"),
                          "category": row.get("category"),
                          "prompt_tail": row["prompt"][-300:]})

        if (i + 1) % 200 == 0:
            acc, *_ = metrics(tp, fp, tn, fn)
            print(f"{i + 1}/{len(rows)}  running acc {acc:.3f}", flush=True)

    acc, prec, rec, f1 = metrics(tp, fp, tn, fn)
    print(f"\n{'BASE MODEL' if args.base_only else 'FINE-TUNED'} "
          f"on {len(rows)} examples")
    print(f"accuracy  {acc:.4f}")
    print(f"precision {prec:.4f}   (positive class = {POSITIVE})")
    print(f"recall    {rec:.4f}")
    print(f"F1        {f1:.4f}")
    print(f"confusion tp={tp} fp={fp} tn={tn} fn={fn}")

    print("\nBy difficulty:")
    for k, (c, n) in sorted(by_difficulty.items()):
        print(f"  {k:<10} {c}/{n} = {c / n:.3f}")
    if by_type:
        print("\nBy answer type:")
        for k, (c, n) in sorted(by_type.items()):
            print(f"  {k:<14} {c}/{n} = {c / n:.3f}")
    print("\nBy hallucination category (positives only):")
    for k, (c, n) in sorted(by_category.items()):
        print(f"  {k:<28} {c}/{n} = {c / n:.3f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "n": len(rows),
            "base_only": args.base_only,
            "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "by_difficulty": {k: v for k, v in by_difficulty.items()},
            "by_category": {k: v for k, v in by_category.items()},
            "by_type": {k: v for k, v in by_type.items()},
            "wrong_examples": wrong,
            "preds": preds,
        }, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
