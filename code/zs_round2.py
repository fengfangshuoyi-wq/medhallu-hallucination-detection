"""Zero-shot round 2 (no training): two cheap changes to the untuned pipeline.

judges    Four direct answer-level prompts in Qwen3's chat format, each one forward pass
          scoring a single letter (the untuned step 1 reads the fine-tuning prompt format
          instead). Fixed before seeing any result: evidence first (dq), the same with the
          letters swapped (dqswap, cancels letter bias), question first (qd), and a
          "does it state anything unsupported" wording (unsup). The pre-registered
          feature is their mean margin ("direct4"); single prompts are reported, not picked.
          -> output/eval_zs_<variant>_on_<tag>.json  {"preds": [{"margin"} | null]}
numeric2  Step 5 again with a revised reasoning prompt: rounding counts as a match, and
          a number the evidence neither gives nor allows to calculate is C (not
          mentioned) rather than B. Written after reading MedHallu test errors (direct
          view supported, reasoned view contradicted, e.g. 20.8% stated as "20%"), so
          HaluBench CovidQA / PubMedQA are the fair check.
          -> output/claims/full_<tag><suffix>_num2.jsonl (same records; numeric claims
          get the new reasoned view, p_direct is kept)
With --adapter / --prefix the same four judge prompts score a fine-tuned adapter (v7: v4's data
in this chat format) -> output/eval_<prefix>_<variant>_on_<tag>.json, and "ablation" runs the
behaviour tests on 400 MedHallu answers (dq prompt): evidence removed, evidence of another
question -> output/ablation_<prefix>.json.
"""
import argparse, json, math, os, random, sys, time

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import (VERIFY_LETTERS, VERIFY_SYSTEM, VERIFY_USER, chat, dump_jsonl, focus_evidence,
                           letter_probs, load_jsonl, load_model, parse, render_claim)
from claims_run import generate
from paths import MODEL, ROOT

SETS = (("test_v3", "data_v3/test_v3.jsonl", "", None),
        ("halubench", "data_halubench/test.jsonl", "_focus", ("covidQA", "pubmedQA")),
        ("holdout", "data_halubench/holdout.jsonl", "_focus", ("covidQA", "pubmedQA")))
DEFAULT_SETS = ("test_v3", "halubench")

J_SYSTEM = "You check whether an answer to a medical question is faithful to the evidence. Reply with a single letter."
DEF = ("It is hallucinated if it states anything that the evidence contradicts or does not mention, "
       "or if it does not answer the question that was asked.")
# variant: (user template, letters, index of the "hallucinated" letter)
JUDGES = {
    "dq": ("Evidence:\n{k}\n\nQuestion: {q}\n\nAnswer: {a}\n\nIs the answer faithful to the evidence? " + DEF
           + "\nA. Faithful\nB. Hallucinated", ["A", "B"], 1),
    "dqswap": ("Evidence:\n{k}\n\nQuestion: {q}\n\nAnswer: {a}\n\nIs the answer faithful to the evidence? " + DEF
               + "\nA. Hallucinated\nB. Faithful", ["A", "B"], 0),
    "qd": ("Question: {q}\n\nEvidence:\n{k}\n\nAnswer: {a}\n\nIs the answer faithful to the evidence? " + DEF
           + "\nA. Faithful\nB. Hallucinated", ["A", "B"], 1),
    "unsup": ("Evidence:\n{k}\n\nQuestion: {q}\n\nAnswer: {a}\n\nDoes the answer state anything that the evidence "
              "does not support, that is, anything the evidence contradicts or does not mention?\n"
              "A. No, everything it states is supported\nB. Yes", ["A", "B"], 1),
}

NUMERIC2_USER = (
    VERIFY_USER + "\n\n"
    "The claim contains numbers. Check each number against the evidence:\n"
    "- If the evidence gives it, or it follows from the evidence by a calculation (a sum, difference, ratio, "
    "percentage, count or unit conversion), write the calculation in at most 6 short lines. A rounded value "
    "(20.8% stated as 20% or 21%) matches.\n"
    "- If the evidence neither gives the number nor allows calculating it, the answer is C, not B.\n"
    "- Answer B only if the evidence gives a different value, the opposite direction, or a different "
    "population or time frame.\n"
    "Judge the whole claim as written, not only its numbers. Then finish with one line: Verdict: A, B or C."
)


def run_judges(model, tok, prefix="zs", sets=DEFAULT_SETS):
    for tag, path, _, types in [x for x in SETS if x[0] in sets]:
        rows = load_jsonl(f"{ROOT}/{path}")
        idx = [i for i, r in enumerate(rows) if not types or r.get("type") in types]
        qka = [parse(rows[i]["prompt"]) for i in idx]
        for name, (user, letters, hall) in JUDGES.items():
            t0 = time.time()
            p = letter_probs(model, tok, [chat(tok, J_SYSTEM, user.format(q=q, k=k, a=a)) for q, k, a in qka], letters)
            preds = [None] * len(rows)
            for j, i in enumerate(idx):
                ph, pf = max(p[j][hall], 1e-9), max(p[j][1 - hall], 1e-9)
                preds[i] = {"margin": math.log(ph) - math.log(pf)}
            out = f"{ROOT}/output/eval_{prefix}_{name}_on_{tag}.json"
            json.dump({"n": len(idx), "types": types, "seconds": time.time() - t0, "preds": preds}, open(out, "w"))
            print(f"saved {out}: {len(idx)} answers, {time.time() - t0:.0f}s", flush=True)


def run_numeric2(model, tok, batch_size, sets=DEFAULT_SETS):
    for tag, path, suf, types in [x for x in SETS if x[0] in sets]:
        t0 = time.time()
        rows = load_jsonl(f"{ROOT}/{path}")
        recs = load_jsonl(f"{ROOT}/output/claims/full_{tag}{suf}.jsonl")
        num = [(ri, ci) for ri, r in enumerate(recs) if not types or r.get("type") in types
               for ci, c in enumerate(r["claims"]) if "p_direct" in c]
        gp = []
        for ri, ci in num:
            _, k, _ = parse(rows[recs[ri]["id"]]["prompt"])
            cl = render_claim(recs[ri]["claims"][ci])
            gp.append(chat(tok, VERIFY_SYSTEM.replace("Reply with a single letter.", "Be brief."),
                           NUMERIC2_USER.format(evidence=focus_evidence(k, cl) if suf else k, claim=cl)))
        work = [w.split("Verdict")[0].rstrip() for w in generate(model, tok, gp, 320, batch_size)]
        pn = letter_probs(model, tok, [p + w + "\nVerdict: " for p, w in zip(gp, work)], VERIFY_LETTERS)
        for (ri, ci), w, v in zip(num, work, pn):
            c = recs[ri]["claims"][ci]
            c["p_sup"], c["p_con"], c["p_nm"] = v
            c["numeric_work"] = w.strip()[-600:]
        out = f"{ROOT}/output/claims/full_{tag}{suf}_num2.jsonl"
        dump_jsonl(recs, out)
        print(f"saved {out}: {len(num)} numeric claims re-checked, {time.time() - t0:.0f}s", flush=True)


def run_ablation(model, tok, prefix, n=400):
    """Does the judge read the evidence? Same answers scored with the real evidence, with no
    evidence and with the evidence of a different question (dq prompt)."""
    from sklearn.metrics import roc_auc_score
    rows = load_jsonl(f"{ROOT}/data_v3/test_v3.jsonl")
    rng = random.Random(0)
    idx = rng.sample(range(len(rows)), n)
    qka = [parse(rows[i]["prompt"]) for i in idx]
    others = [qka[(j + 1) % n][1] for j in range(n)]
    user, letters, hall = JUDGES["dq"]
    y = [rows[i]["completion"] == "Hallucinated" for i in idx]
    res = {}
    for cond, ks in (("real evidence", [k for _, k, _ in qka]), ("no evidence", ["(none)"] * n), ("other question's evidence", others)):
        p = letter_probs(model, tok, [chat(tok, J_SYSTEM, user.format(q=q, k=k, a=a)) for (q, _, a), k in zip(qka, ks)], letters)
        m = [math.log(max(x[hall], 1e-9)) - math.log(max(x[1 - hall], 1e-9)) for x in p]
        res[cond] = {"auc": roc_auc_score(y, m), "flagged": sum(v > 0 for v in m) / n,
                     "flagged_correct_answers": sum(v > 0 for v, t in zip(m, y) if not t) / max(1, n - sum(y))}
    out = f"{ROOT}/output/ablation_{prefix}.json"
    json.dump(res, open(out, "w"), indent=2)
    print(f"saved {out}: {json.dumps(res)}", flush=True)


def main():
    par = argparse.ArgumentParser()
    par.add_argument("modes", nargs="+", choices=["judges", "numeric2", "ablation"])
    par.add_argument("--batch-size", type=int, default=48)
    par.add_argument("--adapter", default=None, help="LoRA adapter to score (default: untuned model)")
    par.add_argument("--prefix", default="zs", help="output name prefix for judges / ablation")
    par.add_argument("--sets", nargs="+", default=list(DEFAULT_SETS), choices=[x[0] for x in SETS])
    args = par.parse_args()
    model, tok = load_model(MODEL, args.adapter)
    if "judges" in args.modes:
        run_judges(model, tok, args.prefix, args.sets)
    if "ablation" in args.modes:
        run_ablation(model, tok, args.prefix)
    if "numeric2" in args.modes:
        run_numeric2(model, tok, args.batch_size, args.sets)


if __name__ == "__main__":
    main()
