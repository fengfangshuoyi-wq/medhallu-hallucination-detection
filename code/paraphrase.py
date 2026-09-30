"""Rewrite MedHallu answers with one LLM so both classes share an author.

Why: ground-truth answers are human-written abstract conclusions and
hallucinated answers are LLM-written, so a detector can score ~91% from
answer style alone (analysis/FINDINGS.md). Paraphrasing BOTH kinds with the
same model and the same prompt removes that authorship signal.

The paraphraser sees ONLY the answer text -- never the question or the
knowledge -- so it cannot "fix" a hallucination while rewriting it.

Output: data_v3/paraphrases.jsonl, one {"src", "para"} per unique answer.
Resumable: answers already in the output file are skipped.
"""
import argparse, json, os, sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from prepare_data_v2 import load_rows

SYSTEM = ("You rewrite short biomedical statements. Rewrite the statement in "
          "your own words and sentence structure. Keep every claim, finding, "
          "number, hedge and conclusion exactly as stated: do not add, remove, "
          "correct or soften any information, and do not add citations. "
          "Output only the rewritten statement.")

# how many source rows per split get paraphrased (time budget)
LIMITS = {"train": 4500, "val": 300, "test": None}


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--model", default="/scratch/pp62/models/Qwen3-8B")
    par.add_argument("--src", default="/scratch/pp62/yf1199/data")
    par.add_argument("--out", default="/scratch/pp62/yf1199/data_v3/paraphrases.jsonl")
    par.add_argument("--batch-size", type=int, default=96)
    par.add_argument("--max-new-tokens", type=int, default=160)
    par.add_argument("--train-rows", type=int, default=LIMITS["train"],
                     help="source train rows to paraphrase (8100 = all)")
    args = par.parse_args()

    LIMITS["train"] = args.train_rows
    answers = []
    for split, lim in LIMITS.items():
        rows = load_rows(os.path.join(args.src, f"{split}.jsonl"))[:lim]
        for r in rows:
            answers += [r["gt"], r["hall"]]
    done = set()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        done = {json.loads(l)["src"] for l in open(args.out)}
    todo = sorted({a for a in answers if a not in done}, key=len)
    print(f"{len(set(answers))} unique answers, {len(todo)} to do", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.eval()
    torch.manual_seed(0)

    def chat(a):
        return tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": a}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)

    with open(args.out, "a", encoding="utf-8") as f:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b:b + args.batch_size]
            enc = tok([chat(a) for a in batch], return_tensors="pt", padding=True,
                      add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                     do_sample=True, temperature=0.7, top_p=0.9,
                                     pad_token_id=tok.pad_token_id)
            outs = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:],
                                    skip_special_tokens=True)
            for a, o in zip(batch, outs):
                o = o.replace("<think>", "").replace("</think>", "").strip()
                f.write(json.dumps({"src": a, "para": o}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{b + len(batch)}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
