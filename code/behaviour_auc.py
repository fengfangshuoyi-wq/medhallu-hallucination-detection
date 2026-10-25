"""Behaviour tests as AUC on the unseen medical HaluBench subsets (CovidQA, PubMedQA).

Does an answer-level judge read the evidence, or does the answer text alone give the label
away? Each answer is scored (same margin as code/evaluate.py: log-likelihood of
"Hallucinated" minus "Not Hallucinated") with
  normal         the real question and evidence
  no_context     question and evidence blanked (answer only)
  other_evidence the evidence of another question of the same subset
A judge that reads the evidence drops towards AUC 0.5 without it and flags most answers when
the evidence belongs to another question. Motivation: v6's training data had an answer-only
cue (fabricated details added as an extra sentence), and v6 is much better than v4 on PubMedQA.
-> output/behaviour_<name>.json
"""
import argparse, json, os, random, sys

import torch
from peft import PeftModel
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from evaluate import LABELS, label_scores, load_jsonl
from prepare_data import build_prompt
from claims_common import parse
from paths import MODEL, ROOT


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--adapter", default=None, help="LoRA adapter; omit for the untuned model")
    par.add_argument("--name", required=True)
    args = par.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    dev = next(model.parameters()).device
    label_ids = [tok(l, add_special_tokens=False)["input_ids"] for l in LABELS]
    rows = load_jsonl(f"{ROOT}/data_halubench/test.jsonl")
    res = {}
    for sub in ("covidQA", "pubmedQA"):
        idx = [i for i, r in enumerate(rows) if r["type"] == sub]
        qka = [parse(rows[i]["prompt"]) for i in idx]
        y = [rows[i]["completion"] == "Hallucinated" for i in idx]
        rng = random.Random(0)
        other = []
        for j, (q, _, _) in enumerate(qka):
            while True:
                o = rng.randrange(len(qka))
                if qka[o][0] != q:
                    other.append(qka[o][1])
                    break
        conds = {"normal": [build_prompt(q, k, a) for q, k, a in qka],
                 "no_context": [build_prompt("", "", a) for _, _, a in qka],
                 "other_evidence": [build_prompt(q, ok, a) for (q, _, a), ok in zip(qka, other)]}
        res[sub] = {}
        for c, prompts in conds.items():
            m = []
            for p in prompts:
                s = label_scores(model, tok, p, label_ids, dev)
                m.append(s[1] - s[0])
            res[sub][c] = {"auc": roc_auc_score(y, m), "flagged": sum(v > 0 for v in m) / len(m),
                           "flagged_correct": sum(v > 0 for v, t in zip(m, y) if not t) / max(1, len(y) - sum(y)),
                           "flagged_hallucinated": sum(v > 0 for v, t in zip(m, y) if t) / max(1, sum(y))}
            print(f"{args.name} {sub:<9} {c:<15} AUC {res[sub][c]['auc']:.3f}  flagged {res[sub][c]['flagged']:.2f} "
                  f"(correct {res[sub][c]['flagged_correct']:.2f}, hallucinated {res[sub][c]['flagged_hallucinated']:.2f})", flush=True)
    out = f"{ROOT}/output/behaviour_{args.name}.json"
    json.dump({"adapter": args.adapter, "results": res}, open(out, "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
