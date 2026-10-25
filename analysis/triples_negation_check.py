"""Do triples that drop the source's negation word actually contradict the source?

`code/triples_compare.py score` counts, per system, triples from negated source texts that
do not contain a negation word themselves (keyword rate). Most of them come from sentences
where the negation belongs to another clause, so this script asks the same NLI judge
(DeBERTa-v3 MNLI/FEVER/ANLI) whether the source contradicts each such triple.
Run after `triples_compare.py qwen` / `openie6`; reads tmp/triples/{units,qwen,openie6}.jsonl.
-> analysis/triples_negation_check.json
(Recorded 2026-10-25 from the ad-hoc run of 2026-10-15 that produced the JSON; same logic.)
"""
import json, os, random, sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from paths import ROOT
from triples_compare import NEG, NLI_MODEL, OUT


def main():
    units = {json.loads(l)["uid"]: json.loads(l) for l in open(f"{OUT}/units.jsonl")}
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    nli = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).eval()
    contradiction = {v.lower(): int(k) for k, v in nli.config.id2label.items()}["contradiction"]
    res = {}
    for name in ("qwen", "openie6"):
        pairs = []
        for l in open(f"{OUT}/{name}.jsonl"):
            r = json.loads(l)
            src = units[r["uid"]]["text"]
            if not NEG.search(src):
                continue
            for t in r["triples"]:
                h = " ".join((t["s"], t["r"], t["o"]))
                if not NEG.search(h):
                    pairs.append((src, h))
        P = []
        with torch.no_grad():
            for b in range(0, len(pairs), 16):
                enc = tok([p for p, _ in pairs[b:b + 16]], [h for _, h in pairs[b:b + 16]], truncation=True,
                          max_length=512, padding=True, return_tensors="pt")
                P += torch.softmax(nli(**enc).logits, -1).tolist()
        con = [(s, h) for (s, h), p in zip(pairs, P) if p.index(max(p)) == contradiction]
        res[name] = {"negated_source_triples_without_negation": len(pairs), "of_which_contradict": len(con)}
        print(f"{name}: {len(pairs)} triples drop the source's negation word; NLI says {len(con)} "
              f"({len(con) / max(1, len(pairs)):.0%}) contradict the source")
        random.seed(1)
        for s, h in random.sample(con, min(3, len(con))):
            print("   SRC:", s[:170])
            print("   TRIPLE:", h[:170])
    json.dump(res, open(f"{ROOT}/analysis/triples_negation_check.json", "w"), indent=2)


if __name__ == "__main__":
    main()
