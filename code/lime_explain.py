"""LIME explanations of answer-level hallucination detectors on MedHallu.

Which words drive the decision: words of the ANSWER or words of the
EVIDENCE (knowledge)? A detector that checks the answer against the evidence
should put substantial weight on evidence words; a style-shortcut detector
(Week 8: v1) should put almost all weight on answer words such as
"journal", "et al", "these data suggest".

Models: untuned Qwen3-8B ("base"), v1 (Week 7), v4 (Week 8), scored with
the training prompt format. Score = log-odds of the first label token,
logit("Hall") - logit("Not"), one forward pass per perturbed prompt.

LIME (Ribeiro et al., 2016), implemented with lime.lime_base.LimeBase:
features = every whitespace word of the answer and of the evidence;
perturbation = drop a random subset of words (as LimeTextExplainer, bow=False);
kernel = sqrt(exp(-d^2 / 25^2)) on cosine distance x 100; weighted ridge.

Output: output/lime/answerlevel.jsonl (one row per example and model).
"""
import argparse, json, os, random, sys, time

import numpy as np
import torch
from lime.lime_base import LimeBase

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import load_jsonl, parse
from prepare_data import build_prompt
from paths import MODEL, ROOT

HALL, NOT = 71845, 2623            # first tokens of "Hallucinated" / "Not Hallucinated" (Qwen3)


@torch.no_grad()
def scores(model, tok, prompts, batch=48):
    enc = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    out = np.zeros(len(enc))
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    dev = next(model.parameters()).device
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        w = max(len(enc[i]) for i in idx)
        x = torch.full((len(idx), w), tok.pad_token_id, dtype=torch.long)
        m = torch.zeros((len(idx), w), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, w - len(enc[i]):] = torch.tensor(enc[i]); m[r, w - len(enc[i]):] = 1
        pos = (m.cumsum(-1) - 1).clamp(min=0)
        lg = model(input_ids=x.to(dev), attention_mask=m.to(dev), position_ids=pos.to(dev)).logits[:, -1, :].float()
        s = (lg[:, HALL] - lg[:, NOT]).cpu().numpy()
        for r, i in enumerate(idx):
            out[i] = s[r]
    return out


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--n-questions", type=int, default=50)
    par.add_argument("--samples", type=int, default=500)
    par.add_argument("--out", default=f"{ROOT}/output/lime/answerlevel.jsonl")
    args = par.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, f"{ROOT}/output/qwen3-8b-lora/final", adapter_name="v1")
    model.load_adapter(f"{ROOT}/output/qwen3-8b-lora-v4/final", adapter_name="v4")
    model.eval()

    rows = load_jsonl(f"{ROOT}/data_v3/test_v3.jsonl")
    byq = {}
    for i, r in enumerate(rows):
        if r["type"] in ("gt", "hallucinated"):
            q, _, _ = parse(r["prompt"])
            byq.setdefault(q, []).append(i)
    qs = sorted(q for q, v in byq.items() if len(v) == 2)
    random.Random(42).shuffle(qs)
    ids = [i for q in qs[:args.n_questions] for i in byq[q]]

    rng = np.random.RandomState(0)
    kernel = lambda d: np.sqrt(np.exp(-(d ** 2) / 25 ** 2))
    lb = LimeBase(kernel, random_state=0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    with open(args.out, "w") as f:
        for n, i in enumerate(ids):
            q, k, a = parse(rows[i]["prompt"])
            aw, kw = a.split(), k.split()
            words = aw + kw
            d = len(words)
            masks = np.ones((args.samples, d), dtype=int)
            for s in range(1, args.samples):
                drop = rng.choice(d, rng.randint(1, d), replace=False)
                masks[s, drop] = 0
            prompts = [build_prompt(q, " ".join(w for w, keep in zip(kw, mk[len(aw):]) if keep),
                                    " ".join(w for w, keep in zip(aw, mk[:len(aw)]) if keep)) for mk in masks]
            dist = 100 * (1 - masks.sum(1) / np.sqrt(masks.sum(1).clip(min=1) * d))
            for name in ("base", "v1", "v4"):
                if name == "base":
                    with model.disable_adapter():
                        sc = scores(model, tok, prompts)
                else:
                    model.set_adapter(name)
                    sc = scores(model, tok, prompts)
                _, exp, r2, _ = lb.explain_instance_with_data(masks, sc[:, None], dist, 0, d, feature_selection="none")
                w = np.zeros(d)
                for j, v in exp:
                    w[j] = v
                f.write(json.dumps({"id": i, "gold": rows[i]["completion"], "model": name, "score": float(sc[0]),
                                    "r2": float(r2), "n_answer_words": len(aw), "words": words,
                                    "weights": [round(float(x), 5) for x in w]}) + "\n")
            f.flush()
            print(f"{n + 1}/{len(ids)} done, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
