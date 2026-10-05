"""Run the claim-level pipeline on one test file: extract, verify, factuality.

Input:  a test jsonl in the project prompt format (prompt / completion / type),
        optionally with a "reasoning" field (team format: (Q, E) -> (R, A)).
Output: one jsonl row per answer, same order as the input:
        {"id", "gold", "type", "parse_ok", "claims": [{claim, ..., source,
          p_sup, p_con, p_nm, p_true, p_false, p_unsure}]}

Extraction sees only the question and the answer (never the evidence), so it
cannot repair a hallucination while rewriting it. Use --reuse-claims to rerun
only verification after changing a verify prompt.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import (ENTAIL_LETTERS, ENTAIL_SYSTEM, ENTAIL_USER, KEEP_IF,
                           EXTRACT_EXAMPLE_ASSISTANT, EXTRACT_EXAMPLE_USER, EXTRACT_SYSTEM,
                           FACT_LETTERS, NUMERIC_USER, focus_evidence, is_numeric, FACT_SYSTEM, FACT_USER, VERIFY_LETTERS, VERIFY_SYSTEM,
                           VERIFY_USER, chat, dump_jsonl, letter_probs, load_jsonl, load_model,
                           parse, parse_claims, render_claim)
from paths import MODEL


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens, batch_size):
    tok.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, t in zip(idx, texts):
            out[i] = t.replace("<think>", "").replace("</think>", "").strip()
        print(f"  extract {min(b + batch_size, len(order))}/{len(order)}", flush=True)
    return out


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--test", required=True)
    par.add_argument("--out", required=True)
    par.add_argument("--model", default=MODEL)
    par.add_argument("--limit", type=int, default=None)
    par.add_argument("--stride", type=int, default=1, help="take every n-th row (balanced pilots)")
    par.add_argument("--reuse-claims", default=None, help="claims jsonl from an earlier run")
    par.add_argument("--shard", default=None, help="k/n: process every n-th selected row from k")
    par.add_argument("--batch-size", type=int, default=64)
    par.add_argument("--max-new-tokens", type=int, default=1024)
    par.add_argument("--no-roundtrip", action="store_true", help="skip the claim-in-answer check")
    par.add_argument("--focus", action="store_true", help="put the most relevant evidence sentences first")
    par.add_argument("--numeric-reasoning", action="store_true",
                     help="reason-then-score for claims that contain numbers")
    args = par.parse_args()

    rows = load_jsonl(args.test)
    ids = list(range(0, len(rows), args.stride))[:args.limit]
    if args.shard:
        k, n = map(int, args.shard.split("/"))
        ids = ids[k::n]
    model, tok = load_model(args.model)
    t0 = time.time()

    # ---- 1. extraction --------------------------------------------------
    if args.reuse_claims:
        prev = {r["id"]: r for r in load_jsonl(args.reuse_claims)}
        recs = [dict(prev[i]) for i in ids]
    else:
        prompts, meta = [], []
        for i in ids:
            q, k, a = parse(rows[i]["prompt"])
            for source, text in (("reasoning", rows[i].get("reasoning")), ("answer", a)):
                if text:
                    prompts.append(chat(tok, EXTRACT_SYSTEM, f"Question: {q}\nAnswer: {text}",
                                        (EXTRACT_EXAMPLE_USER, EXTRACT_EXAMPLE_ASSISTANT)))
                    meta.append((i, source, text))
        raw = generate(model, tok, prompts, args.max_new_tokens, args.batch_size)
        by_id = {i: {"id": i, "gold": rows[i]["completion"], "type": rows[i].get("type"),
                     "parse_ok": True, "claims": [], "dropped": []} for i in ids}
        for (i, source, text), r in zip(meta, raw):
            claims, ok = parse_claims(r, text)
            by_id[i]["parse_ok"] &= ok
            for c in claims:
                # the question is part of the round-trip text: short answers ("2, 2", "No.")
                # only become checkable claims together with the question
                c["source"], c["_text"] = source, f"Question: {parse(rows[i]['prompt'])[0]}\nAnswer: {text}"
            by_id[i]["claims"] += claims
        recs = [by_id[i] for i in ids]
        if not args.no_roundtrip:
            flat = [c for r in recs for c in r["claims"]]
            pe = letter_probs(model, tok, [chat(tok, ENTAIL_SYSTEM, ENTAIL_USER.format(
                answer=c["_text"], claim=c["claim"])) for c in flat], ENTAIL_LETTERS)
            for c, p in zip(flat, pe):
                c["p_in_answer"] = p[0]
            for r in recs:
                keep = [c for c in r["claims"] if c["p_in_answer"] >= KEEP_IF]
                r["dropped"] = [c["claim"] for c in r["claims"] if c["p_in_answer"] < KEEP_IF]
                r["claims"] = keep or sorted(r["claims"], key=lambda c: -c["p_in_answer"])[:1]
        for r in recs:
            for c in r["claims"]:
                c.pop("_text", None)
    n_claims = sum(len(r["claims"]) for r in recs)
    print(f"extraction: {len(recs)} answers, {n_claims} claims, "
          f"parse ok {sum(r['parse_ok'] for r in recs)}/{len(recs)}, "
          f"dropped by round trip {sum(len(r.get('dropped', [])) for r in recs)}, {time.time() - t0:.0f}s", flush=True)

    # ---- 2. verification against the evidence ---------------------------
    flat = [(ri, ci) for ri, r in enumerate(recs) for ci in range(len(r["claims"]))]
    vp, fp = [], []
    for ri, ci in flat:
        _, k, _ = parse(rows[recs[ri]["id"]]["prompt"])
        claim = render_claim(recs[ri]["claims"][ci])
        ev = focus_evidence(k, claim) if args.focus else k
        vp.append(chat(tok, VERIFY_SYSTEM, VERIFY_USER.format(evidence=ev, claim=claim)))
        fp.append(chat(tok, FACT_SYSTEM, FACT_USER.format(claim=claim)))
    pv = letter_probs(model, tok, vp, VERIFY_LETTERS)
    print(f"verification done, {time.time() - t0:.0f}s", flush=True)
    pf = letter_probs(model, tok, fp, FACT_LETTERS)
    print(f"factuality done, {time.time() - t0:.0f}s", flush=True)
    for (ri, ci), v, f in zip(flat, pv, pf):
        c = recs[ri]["claims"][ci]
        c["p_sup"], c["p_con"], c["p_nm"] = v
        c["p_true"], c["p_false"], c["p_unsure"] = f

    # ---- 3. numeric claims: reason, then score the verdict --------------
    if args.numeric_reasoning:
        num = [(ri, ci) for ri, ci in flat if is_numeric(recs[ri]["claims"][ci])]
        gp = []
        for ri, ci in num:
            _, k, _ = parse(rows[recs[ri]["id"]]["prompt"])
            cl = render_claim(recs[ri]["claims"][ci])
            gp.append(chat(tok, VERIFY_SYSTEM.replace("Reply with a single letter.", "Be brief."),
                           NUMERIC_USER.format(evidence=focus_evidence(k, cl) if args.focus else k, claim=cl)))
        work = generate(model, tok, gp, 320, max(8, args.batch_size // 4)) if gp else []
        scored = []
        for p, w in zip(gp, work):
            w = w.split("Verdict")[0].rstrip()
            scored.append(p + w + "\nVerdict: ")
        pn = letter_probs(model, tok, scored, VERIFY_LETTERS) if scored else []
        for (ri, ci), w, v in zip(num, work, pn):
            c = recs[ri]["claims"][ci]
            c["p_direct"] = [c["p_sup"], c["p_con"], c["p_nm"]]
            c["p_sup"], c["p_con"], c["p_nm"] = v
            c["numeric_work"] = w.split("Verdict")[0].strip()[-600:]
        print(f"numeric reasoning on {len(num)} claims, {time.time() - t0:.0f}s", flush=True)

    dump_jsonl(recs, args.out)
    print(f"saved {args.out}  total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
