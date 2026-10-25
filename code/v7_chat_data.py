"""v7: v4's training data in Qwen3's chat format with a single-letter verdict.

Why: the untuned model judges much better in its chat format than in the fine-tuning prompt
format v1-v4 were trained in (four chat prompts, mean: CovidQA 0.947 vs 0.865, MedHallu 0.954
vs 0.925), and v4 transfers badly to PubMedQA when the calibrator is fitted elsewhere
(leave-one-dataset-out accuracy 0.78). v7 changes only the format: same examples and labels
as data_v4, each written with one of the four judge prompts of zs_round2.py (chosen at
random; the letter-swapped one half of the time, so neither letter nor wording carries the
label), target = the letter.
Evaluation reads the same four prompts and averages them, as for direct4.
-> data_v7/{train,val}.jsonl
"""
import json, os, random, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import chat, dump_jsonl, load_jsonl, parse
from paths import MODEL, ROOT
from zs_round2 import J_SYSTEM, JUDGES


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    rng = random.Random(42)
    os.makedirs(f"{ROOT}/data_v7", exist_ok=True)
    for split in ("train", "val"):
        out, used = [], Counter()
        for ex in load_jsonl(f"{ROOT}/data_v4/{split}.jsonl"):
            q, k, a = parse(ex["prompt"])
            # dqswap is the only prompt with A = hallucinated: weight it 1/2 so the letter carries no label
            name = rng.choices(["dq", "dqswap", "qd", "unsup"], weights=[1, 3, 1, 1])[0]
            user, letters, hall = JUDGES[name]
            target = letters[hall] if ex["completion"] == "Hallucinated" else letters[1 - hall]
            out.append({"prompt": chat(tok, J_SYSTEM, user.format(q=q, k=k, a=a)), "completion": target,
                        "difficulty": ex.get("difficulty"), "category": ex.get("category"), "variant": name})
            used[name, target] += 1
        dump_jsonl(out, f"{ROOT}/data_v7/{split}.jsonl")
        print(f"{split}: {len(out)} examples; (variant, letter) {dict(sorted(used.items()))}", flush=True)
    print("example:\n" + out[0]["prompt"][-600:] + out[0]["completion"])


if __name__ == "__main__":
    main()
