"""Triple extraction: an LLM (Qwen3-8B) vs a BERT-based open IE system (OpenIE6).

Question (user, 2026-10-15): can triples be extracted fast and accurately,
e.g. with BERT, for a knowledge-graph check of answers against evidence?
Requirement: a triple may LOSE details, but must never CONTRADICT its source
(a dropped "not" or "may" turns it into a different claim).

Data: 100 MedHallu test questions (test_v3), each with its correct and its
hallucinated answer (200 answers) and its evidence abstract, split into
sentences with the same splitter for both systems.

Modes:
  prepare   (CPU)  pick the sample, write tmp/triples/units.jsonl (one row per
                   text unit: answer or evidence sentence) and sentences.txt
                   (one sentence per line, OpenIE6 input)
  qwen      (GPU)  Qwen3-8B extraction with polarity rules -> tmp/triples/qwen.jsonl
  openie6   (CPU)  parse OpenIE6 predictions.txt -> tmp/triples/openie6.jsonl
  score     (CPU)  for each system: polarity kept (negation / hedge words of the
                   source also in the triple), NLI judgement of source -> triple
                   with an independent model (DeBERTa-v3 MNLI/FEVER/ANLI):
                   entailed / neutral / contradicted, coverage and speed.
                   -> analysis/triples_compare.json
"""
import argparse, json, os, re, sys, time

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import chat, dump_jsonl, load_jsonl, parse
from paths import MODEL, ROOT

OUT = f"{ROOT}/tmp/triples"
NEG = re.compile(r"\b(not|no|never|none|neither|nor|without|cannot|fail(?:s|ed)?\s+to)\b|n't\b", re.I)
HEDGE = re.compile(r"\b(may|might|could|possibly|probably|likely|suggests?|suggested|appears?|seems?|potentially)\b", re.I)
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

SYSTEM = (
    "You extract knowledge triples from biomedical text for fact-checking.\n"
    "Rules:\n"
    "- Each triple is subject, relation, object, with ONE relation. Split \"X reduces A and B\" into two triples.\n"
    "- The relation MUST keep negation and hedging words: \"did not reduce\", \"is not associated with\", "
    "\"may increase\", \"was not significantly different from\". Never drop not, no, never, without, may, might, "
    "suggests.\n"
    "- Keep the direction of comparisons: the subject is what the text says is higher, lower, better or worse.\n"
    "- Put extra details in \"qual\" with only the keys that apply: population, comparison, value, unit, time. "
    "Losing other details is acceptable; changing the meaning is not.\n"
    "- Replace pronouns with what they refer to, using the context. Reuse the text's own words.\n"
    "- Every text that states something (a definition, finding, method or background fact) gives at least one "
    "triple, e.g. \"Metformin is the first-line drug for type 2 diabetes.\" -> "
    "[{\"s\": \"metformin\", \"r\": \"is the first-line drug for\", \"o\": \"type 2 diabetes\", \"qual\": {}}]. "
    "Return [] only for text with no statement at all.\n"
    "Return only a JSON list of {\"s\": subject, \"r\": relation, \"o\": object, \"qual\": {...}}."
)
# prompt 1 (2026-10-15 03:50) also said "Return [] if the text states no fact"; Qwen then returned []
# for 58% of evidence sentences, including plain definitions. Its output is kept as qwen_prompt1.jsonl.
EX_USER = ("Context: Does early surfactant treatment reduce mortality in premature infants?\n"
           "Text: No. Early surfactant did not lower 28-day mortality (12% vs 13%) in infants born before 30 weeks, "
           "although it may reduce chronic lung disease.")
EX_ASSISTANT = json.dumps([
    {"s": "early surfactant treatment", "r": "does not reduce", "o": "mortality",
     "qual": {"population": "premature infants"}},
    {"s": "early surfactant", "r": "did not lower", "o": "28-day mortality",
     "qual": {"population": "infants born before 30 weeks", "value": "12% vs 13%", "time": "28 days"}},
    {"s": "early surfactant", "r": "may reduce", "o": "chronic lung disease",
     "qual": {"population": "infants born before 30 weeks"}}])


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text) if len(s.split()) >= 4]


def prepare(n_questions=100):
    rows = load_jsonl(f"{ROOT}/data_v3/test_v3.jsonl")
    by_k = {}
    for i, r in enumerate(rows):
        if r.get("type") in ("gt", "hallucinated"):
            q, k, a = parse(r["prompt"])
            by_k.setdefault(k, {"q": q})[r["type"]] = (i, a)
    picked = [(k, v) for k, v in by_k.items() if "gt" in v and "hallucinated" in v][:n_questions]
    units = []
    for qi, (k, v) in enumerate(picked):
        for t in ("gt", "hallucinated"):
            i, a = v[t]
            units.append({"uid": f"q{qi}_{t}", "kind": "answer", "label": t, "row": i, "context": v["q"],
                          "sentences": sentences(a) or [a.strip()], "text": a})
        for si, s in enumerate(sentences(k)):
            units.append({"uid": f"q{qi}_ev{si}", "kind": "evidence", "context": k, "sentences": [s], "text": s})
    os.makedirs(OUT, exist_ok=True)
    dump_jsonl(units, f"{OUT}/units.jsonl")
    with open(f"{OUT}/sentences.txt", "w") as f:
        for u in units:
            for s in u["sentences"]:
                f.write(s.rstrip() + ("" if s.rstrip().endswith(".") else ".") + "\n")
    print(f"{len(picked)} questions, {sum(u['kind'] == 'answer' for u in units)} answers, "
          f"{sum(u['kind'] == 'evidence' for u in units)} evidence sentences, "
          f"{sum(len(u['sentences']) for u in units)} sentences -> {OUT}")


def parse_list(raw):
    start = raw.find("[")
    if start < 0:
        return []
    dec, pos, items = json.JSONDecoder(), start + 1, []
    while pos < len(raw):
        while pos < len(raw) and raw[pos] in " \n\r\t,":
            pos += 1
        if pos >= len(raw) or raw[pos] != "{":
            break
        try:
            obj, pos = dec.raw_decode(raw, pos)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict) and all(str(obj.get(x, "")).strip() for x in ("s", "r", "o")):
            items.append({"s": str(obj["s"]), "r": str(obj["r"]), "o": str(obj["o"]),
                          "qual": obj.get("qual") if isinstance(obj.get("qual"), dict) else {}})
    return items


def qwen():
    from claims_common import load_model
    from claims_run import generate
    units = load_jsonl(f"{OUT}/units.jsonl")
    model, tok = load_model(MODEL)
    prompts = [chat(tok, SYSTEM, f"Context: {u['context']}\nText: {u['text']}", (EX_USER, EX_ASSISTANT)) for u in units]
    t0 = time.time()
    raw = generate(model, tok, prompts, 600, 64)
    secs = time.time() - t0
    out = [{"uid": u["uid"], "triples": parse_list(r), "raw": r} for u, r in zip(units, raw)]
    dump_jsonl(out, f"{OUT}/qwen.jsonl")
    json.dump({"seconds": secs, "units": len(units), "hardware": "1 GPU (gpuhopper H200)"},
              open(f"{OUT}/qwen_time.json", "w"))
    print(f"qwen: {len(units)} units in {secs:.0f}s")


def openie6(pred_path, seconds=None, hardware="CPU"):
    """OpenIE6 <out>.oie: a (NLTK-tokenised) sentence line, then lines '<score>: (<arg1>; <rel>; <arg2>)', blank line."""
    units = load_jsonl(f"{OUT}/units.jsonl")
    blocks, cur = [], None
    for line in open(pred_path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            cur = None
            continue
        m = re.match(r"^\s*-?[\d.]+:\s*\((.*)\)\s*$", line)
        if m and cur is not None:
            parts = [p.strip() for p in m.group(1).split("; ")]
            if len(parts) >= 3:
                cur["triples"].append({"s": parts[0], "r": parts[1], "o": " ".join(parts[2:]), "qual": {}})
        else:
            cur = {"sentence": line.strip(), "triples": []}
            blocks.append(cur)
    norm = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())
    bys = {}
    for b in blocks:
        bys.setdefault(norm(b["sentence"]), []).extend(b["triples"])
    out, missing = [], 0
    for u in units:
        tr = []
        for s in u["sentences"]:
            key = norm(s.rstrip() + ("" if s.rstrip().endswith(".") else "."))
            if key in bys:
                tr += bys[key]
            else:
                missing += 1
        out.append({"uid": u["uid"], "triples": tr})
    dump_jsonl(out, f"{OUT}/openie6.jsonl")
    if seconds:
        json.dump({"seconds": seconds, "units": len(units), "hardware": hardware}, open(f"{OUT}/openie6_time.json", "w"))
    print(f"openie6: {len(blocks)} sentence blocks parsed, {missing} unit sentences not matched")


def score(systems):
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    units = {u["uid"]: u for u in load_jsonl(f"{OUT}/units.jsonl")}
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    nli = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).eval()
    lab = {v.lower(): k for k, v in nli.config.id2label.items()}
    report = {}
    for name in systems:
        path = f"{OUT}/{name}.jsonl"
        if not os.path.exists(path):
            continue
        res = load_jsonl(path)
        pairs, meta = [], []
        n_units, n_with = 0, 0
        neg_src = neg_kept = hed_src = hed_kept = 0
        for r in res:
            u = units[r["uid"]]
            n_units += 1
            n_with += bool(r["triples"])
            for t in r["triples"]:
                text = f"{t['s']} {t['r']} {t['o']}"
                # the source of a triple: the unit text (answer or one evidence sentence)
                pairs.append((u["text"], text))
                src_neg, src_hed = bool(NEG.search(u["text"])), bool(HEDGE.search(u["text"]))
                meta.append(u["kind"])
                if src_neg:
                    neg_src += 1
                    neg_kept += bool(NEG.search(text))
                if src_hed:
                    hed_src += 1
                    hed_kept += bool(HEDGE.search(text))
        probs = []
        with torch.no_grad():
            for b in range(0, len(pairs), 32):
                enc = tok([p for p, _ in pairs[b:b + 32]], [h for _, h in pairs[b:b + 32]], truncation=True,
                          max_length=512, padding=True, return_tensors="pt")
                probs += torch.softmax(nli(**enc).logits, -1).tolist()
        P = np.array(probs) if probs else np.zeros((0, 3))
        verdict = P.argmax(1) if len(P) else np.array([])
        frac = lambda k: float((verdict == lab[k]).mean()) if len(P) else float("nan")
        tm = json.load(open(f"{OUT}/{name}_time.json")) if os.path.exists(f"{OUT}/{name}_time.json") else {}
        report[name] = {
            "triples": len(pairs), "units": n_units, "units_with_triples": n_with,
            "triples_per_unit": len(pairs) / max(1, n_units),
            "source_entails_triple": frac("entailment"), "neutral": frac("neutral"),
            "triple_contradicts_source": frac("contradiction"),
            "negation_kept_when_source_negated": neg_kept / max(1, neg_src), "n_triples_from_negated_sources": neg_src,
            "hedge_kept_when_source_hedged": hed_kept / max(1, hed_src), "n_triples_from_hedged_sources": hed_src,
            "time": tm,
        }
        print(name, json.dumps(report[name], indent=1))
    path = f"{ROOT}/analysis/triples_compare.json"
    old = json.load(open(path)) if os.path.exists(path) else {}
    json.dump({**old, **report}, open(path, "w"), indent=2)


def main():
    par = argparse.ArgumentParser()
    par.add_argument("mode", choices=["prepare", "qwen", "openie6", "score"])
    par.add_argument("--pred", default=f"{OUT}/openie6_predictions.txt")
    par.add_argument("--seconds", type=float, default=None)
    par.add_argument("--hardware", default="CPU")
    par.add_argument("--systems", nargs="+", default=["qwen", "openie6"])
    args = par.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "qwen":
        qwen()
    elif args.mode == "openie6":
        openie6(args.pred, args.seconds, args.hardware)
    else:
        score(args.systems)


if __name__ == "__main__":
    main()
