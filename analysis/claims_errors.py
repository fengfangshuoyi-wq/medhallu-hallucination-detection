"""Error analysis for the claim-level pipeline.

Prints the most confident mistakes (out-of-fold p_hallucination from
analysis/claims_eval.py): hallucinated answers scored as safe, and correct
answers scored as hallucinated, with every claim and its probabilities, so
each error can be put down to extraction (claim wrong or missing) or to
verification (claim right, judgement wrong).

Usage: python3 analysis/claims_errors.py <name> <test.jsonl> <claims.jsonl> [n] [method]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from claims_common import load_jsonl, parse
from paths import ROOT


def show(rows, rec, score, width=160):
    q, k, a = parse(rows[rec["id"]]["prompt"])
    print(f"--- id={rec['id']} gold={rec['gold']} type={rec.get('type')} score={score:.3f} parse_ok={rec['parse_ok']}")
    print(f"Q: {q[:width]}")
    print(f"A: {a[:400]}")
    print(f"E (tail): ...{k[-350:]}")
    for c in rec["claims"]:
        print(f"   sup={c['p_sup']:.2f} con={c['p_con']:.2f} nm={c['p_nm']:.2f} false={c['p_false']:.2f} | {c['claim'][:width]}")


def main():
    name, test_path, claims_path = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    method = sys.argv[5] if len(sys.argv) > 5 else "claims-cv"
    rows = load_jsonl(test_path)
    recs = {r["id"]: r for r in load_jsonl(claims_path)}
    oof = load_jsonl(os.path.join(ROOT, "output", f"claims_oof_{name}.jsonl"))
    missed = sorted([o for o in oof if o["gold"] == "Hallucinated"], key=lambda o: o[method])[:n]
    false_alarm = sorted([o for o in oof if o["gold"] != "Hallucinated"], key=lambda o: -o[method])[:n]
    print(f"===== {name}: hallucinations scored as SAFE ({method})")
    for o in missed:
        show(rows, recs[o["id"]], o[method])
    print(f"\n===== {name}: correct answers scored as HALLUCINATED ({method})")
    for o in false_alarm:
        show(rows, recs[o["id"]], o[method])


if __name__ == "__main__":
    main()
