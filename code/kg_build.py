"""Knowledge-graph signal for the calibrator (user's idea, 2026-10-15).

Evidence -> triples -> per-question graph; answer -> triples; compare. The
graph is an EXTRA calibrator signal, not a filter in front of the LLM
verifier (analysis/FINDINGS_TRIPLES.md: extraction loses details).

Stages for one test set (--dataset test_v3 | ragtruth | halubench), each
resumable from its output file:
  1. extract  Qwen3-8B with the polarity rules of code/triples_compare.py:
              every evidence sentence (context = the two sentences before it)
              and every answer (context = the question).
              -> output/kg/<tag>_triples.jsonl
  2. filter   independent NLI (DeBERTa-v3 MNLI/FEVER/ANLI): keep a triple only
              if its source text entails it ("s r o"), so no edge contradicts
              its sentence (the user's requirement).
  3. match    for each answer triple, the closest evidence triple of the same
              question: SapBERT cosine of subject/object (either orientation);
              then NLI(evidence triple -> answer triple).
              -> output/kg/<tag>_match.jsonl: per answer, per triple
                 {best_sim, p_ent, p_neu, p_con}; features in analysis/kg_eval.py
"""
import argparse, json, os, re, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import chat, dump_jsonl, load_jsonl, parse
from paths import MODEL, ROOT
from triples_compare import EX_ASSISTANT, EX_USER, NLI_MODEL, SYSTEM, parse_list

SAPBERT = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
DATA = {"test_v3": "data_v3/test_v3.jsonl", "ragtruth": "data_ragtruth/test_qa.jsonl",
        "halubench": "data_halubench/test.jsonl"}
OUT = f"{ROOT}/output/kg"


def sentences(t):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", t) if len(s.split()) >= 4]


def units_for(tag):
    rows = load_jsonl(f"{ROOT}/{DATA[tag]}")
    ev_id, units = {}, []
    for i, r in enumerate(rows):
        q, k, a = parse(r["prompt"])
        if k not in ev_id:
            e = ev_id[k] = len(ev_id)
            ss = sentences(k)
            for j, s in enumerate(ss):
                units.append({"uid": f"e{e}_{j}", "ev": e, "text": s, "context": " ".join(ss[max(0, j - 2):j])})
        units.append({"uid": f"a{i}", "row": i, "ev": ev_id[k], "text": a.strip(), "context": q})
    return units


def extract(tag, batch):
    from claims_run import generate
    from claims_common import load_model
    path = f"{OUT}/{tag}_triples.jsonl"
    if os.path.exists(path):
        return load_jsonl(path)
    units = units_for(tag)
    model, tok = load_model(MODEL)
    prompts = [chat(tok, SYSTEM, f"Context: {u['context'] or '(none)'}\nText: {u['text']}", (EX_USER, EX_ASSISTANT))
               for u in units]
    t0 = time.time()
    raw = generate(model, tok, prompts, 256, batch)
    for u, r in zip(units, raw):
        u["triples"] = parse_list(r)
    dump_jsonl(units, path)
    print(f"{tag}: extracted {sum(len(u['triples']) for u in units)} triples from {len(units)} units "
          f"in {time.time() - t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()
    return units


class NLI:
    def __init__(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(NLI_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).cuda().eval()
        lab = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.order = [lab["entailment"], lab["neutral"], lab["contradiction"]]

    @torch.no_grad()
    def __call__(self, pairs, bs=256):
        out = []
        for b in range(0, len(pairs), bs):
            enc = self.tok([p for p, _ in pairs[b:b + bs]], [h for _, h in pairs[b:b + bs]], truncation=True,
                           max_length=320, padding=True, return_tensors="pt").to("cuda")
            out += torch.softmax(self.model(**enc).logits.float(), -1)[:, self.order].cpu().tolist()
        return np.array(out).reshape(-1, 3)


class Embed:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(SAPBERT)
        self.model = AutoModel.from_pretrained(SAPBERT).cuda().eval()

    @torch.no_grad()
    def __call__(self, texts, bs=512):
        out = []
        for b in range(0, len(texts), bs):
            enc = self.tok(texts[b:b + bs], truncation=True, max_length=32, padding=True, return_tensors="pt").to("cuda")
            v = self.model(**enc).last_hidden_state[:, 0].float()          # [CLS], as SapBERT is trained
            out.append(torch.nn.functional.normalize(v, dim=-1).cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, 768))


tri_text = lambda t: f"{t['s']} {t['r']} {t['o']}"


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--dataset", nargs="+", default=["test_v3"])
    par.add_argument("--batch", type=int, default=128)
    args = par.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for tag in args.dataset:
        units = extract(tag, args.batch)
        t0 = time.time()
        nli, emb = NLI(), Embed()
        flat = [(u, t) for u in units for t in u["triples"]]
        p = nli([(u["text"], tri_text(t)) for u, t in flat])
        for (u, t), q in zip(flat, p):
            t["src_nli"] = [round(float(x), 4) for x in q]
        keep = lambda t: int(np.argmax(t["src_nli"])) == 0
        n_keep = sum(keep(t) for _, t in flat)
        print(f"{tag}: {n_keep}/{len(flat)} triples entailed by their source, {time.time() - t0:.0f}s", flush=True)

        ev_tr, ans = {}, []
        for u in units:
            kept = [t for t in u["triples"] if keep(t)]
            if "row" in u:
                ans.append((u, kept))
            else:
                ev_tr.setdefault(u["ev"], []).extend(dict(t, sent=u["text"]) for t in kept)
        ents = sorted({x.lower() for ts in ev_tr.values() for t in ts for x in (t["s"], t["o"])} |
                      {x.lower() for _, ts in ans for t in ts for x in (t["s"], t["o"])})
        V = emb(ents)
        idx = {e: i for i, e in enumerate(ents)}
        vec = lambda x: V[idx[x.lower()]]
        pairs, slots, out = [], [], []
        for u, ts in ans:
            cand = ev_tr.get(u["ev"], [])
            rec = {"row": u["row"], "n_answer_triples": len(u["triples"]), "n_kept": len(ts),
                   "n_evidence_triples": len(cand), "triples": []}
            if cand:
                Es = np.stack([vec(t["s"]) for t in cand]); Eo = np.stack([vec(t["o"]) for t in cand])
            for t in ts:
                if not cand:
                    rec["triples"].append({"best_sim": 0.0, "p": None})
                    continue
                s, o = vec(t["s"]), vec(t["o"])
                sim = np.maximum((Es @ s + Eo @ o) / 2, (Es @ o + Eo @ s) / 2)
                j = int(sim.argmax())
                rec["triples"].append({"triple": tri_text(t), "best_sim": round(float(sim[j]), 4),
                                       "match": tri_text(cand[j]), "match_sentence": cand[j]["sent"]})
                pairs.append((tri_text(cand[j]), tri_text(t)))
                slots.append(rec["triples"][-1])
            out.append(rec)
        q = nli(pairs)
        for sl, v in zip(slots, q):
            sl["p"] = [round(float(x), 4) for x in v]        # entail, neutral, contradict
        dump_jsonl(out, f"{OUT}/{tag}_match.jsonl")
        print(f"{tag}: matched {len(pairs)} answer triples against {sum(len(v) for v in ev_tr.values())} "
              f"evidence edges, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
