"""Revision check: let the untuned model minimally correct the answer against the evidence,
then measure what it had to change (an alternative answer-level signal, no training).

Why: missed HaluBench PubMedQA hallucinations are mostly one swapped key term (VCAM-1 ->
ICAM-1, left -> right ventricular, stromal -> tumour compartment, multiple -> single target,
Bcl-2-dependent -> independent). The claim verifier rates the whole claim and lets a
mostly-matching claim pass; a correction has to name the word that is wrong.
Word-level diff of answer vs correction:
  sub   share of answer words replaced (a wrong word, number, name or direction)
  del   share of answer words deleted (a statement the evidence does not support)
  flip  the leading Yes/No was reversed
Output: output/eval_revise_on_<tag>.json {"preds": [{"margin": sub + del, "sub", "del", "flip",
"revised"} | null]} aligned with the rows of the test file.
"""
import argparse, difflib, json, os, re, sys, time

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import chat, load_jsonl, load_model, parse
from claims_run import generate
from paths import MODEL, ROOT

SETS = {"test_v3": ("data_v3/test_v3.jsonl", None),
        "halubench": ("data_halubench/test.jsonl", ("covidQA", "pubmedQA"))}
SYSTEM = "You correct answers to medical questions so that they are faithful to the evidence. Change as little as possible."
USER = ("Question: {q}\n\nEvidence:\n{k}\n\nAnswer: {a}\n\n"
        "Rewrite the answer so that everything it states is supported by the evidence. Replace a wrong word, "
        "number, name or direction with the one the evidence supports, and delete a statement the evidence "
        "does not support. Keep every other word exactly as it is. If the answer is already fully supported, "
        "repeat it unchanged. Return only the corrected answer.")
WORDS = re.compile(r"[a-z0-9]+")


def diff(answer, revised):
    a, r = WORDS.findall(answer.lower()), WORDS.findall(revised.lower())
    sub = dele = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, r, autojunk=False).get_opcodes():
        if op == "replace":
            sub += i2 - i1
        elif op == "delete":
            dele += i2 - i1
    yn = lambda w: w[0] if w and w[0] in ("yes", "no") else None
    flip = yn(a) is not None and yn(r) is not None and yn(a) != yn(r)
    n = max(1, len(a))
    return sub / n, dele / n, float(flip)


def clean(text):
    text = re.sub(r"^\s*(corrected answer|answer)\s*:\s*", "", text.strip(), flags=re.I)
    return text.strip().strip('"').strip()


def main():
    par = argparse.ArgumentParser()
    par.add_argument("tags", nargs="+", choices=list(SETS))
    par.add_argument("--batch-size", type=int, default=64)
    par.add_argument("--limit", type=int, default=None, help="smoke test: first n selected rows")
    args = par.parse_args()
    model, tok = load_model(MODEL)
    for tag in args.tags:
        t0 = time.time()
        path, types = SETS[tag]
        rows = load_jsonl(f"{ROOT}/{path}")
        idx = [i for i, r in enumerate(rows) if not types or r.get("type") in types][:args.limit]
        qka = [parse(rows[i]["prompt"]) for i in idx]
        prompts = [chat(tok, SYSTEM, USER.format(q=q, k=k, a=a)) for q, k, a in qka]
        budget = max(len(tok(a, add_special_tokens=False)["input_ids"]) for _, _, a in qka)
        # long CovidQA papers: smaller batches (batch 64 ran out of memory on 140 GB)
        lens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        revised = [None] * len(prompts)
        for lo, hi, bs in ((0, 1500, args.batch_size), (1500, 3000, max(1, args.batch_size // 4)), (3000, 10 ** 9, 4)):
            part = [j for j, n in enumerate(lens) if lo <= n < hi]
            if part:
                for j, t in zip(part, generate(model, tok, [prompts[j] for j in part], min(512, int(budget * 1.3) + 32), bs)):
                    revised[j] = clean(t)
        preds = [None] * len(rows)
        for i, (q, k, a), r in zip(idx, qka, revised):
            sub, dele, flip = diff(a, r)
            preds[i] = {"margin": sub + dele, "sub": sub, "del": dele, "flip": flip, "revised": r}
        out = f"{ROOT}/output/eval_revise_on_{tag}{'_smoke' if args.limit else ''}.json"
        json.dump({"n": len(idx), "types": types, "seconds": time.time() - t0, "preds": preds}, open(out, "w"))
        changed = sum(p["margin"] > 0 for p in preds if p)
        print(f"saved {out}: {len(idx)} answers, {changed} changed, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
