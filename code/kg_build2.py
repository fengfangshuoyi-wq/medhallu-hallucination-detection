"""Knowledge-graph signal, version 2 (reuses the triples of code/kg_build.py).

Version 1 (analysis/FINDINGS_KG.md) added +0.004 AUC on MedHallu and nothing
significant elsewhere. Diagnosis and the changes made here:
  1. Hypothesis and aim sentences became edges ("NNSP may improve perfusion")
     that correct answers contradict.  -> Qwen3-8B labels the role of every
     evidence sentence (background / aim-hypothesis / method / result /
     conclusion, one forward pass, letter probabilities); edges from aim or
     hypothesis sentences are dropped.
  2. SapBERT is built for short concept names, but subjects/objects average
     11 words.  -> match whole triples with a biomedical sentence encoder
     (S-PubMedBert-MS-MARCO, mean pooling).
  3. One evidence sentence with several facts became one merged edge, so a
     specific fact of an answer had no edge.  -> also compare each answer
     triple with the 3 most similar evidence SENTENCES directly (NLI
     sentence -> answer triple), the graph serving as an index.

Per answer triple (answer triples entailed by their answer, as in v1):
  edge_sim, edge_p    closest non-hypothesis edge: cosine, NLI(edge -> triple)
  sent_p              NLI(sentence -> triple) for the top-3 non-hypothesis sentences
Output: output/kg/<tag>_match2.jsonl, output/kg/<tag>_roles.jsonl
"""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from claims_common import chat, dump_jsonl, letter_probs, load_jsonl, load_model
from kg_build import NLI, OUT, tri_text
from paths import MODEL, ROOT

ENCODER = "pritamdeka/S-PubMedBert-MS-MARCO"
ROLE_SYSTEM = "You label the role of one sentence from a study abstract or a passage. Reply with a single letter."
ROLE_USER = ("Previous text: {context}\nSentence: {text}\n\n"
             "What does the sentence do?\n"
             "A. Background or context: facts known before the study, definitions, general statements.\n"
             "B. Aim, question or hypothesis: what the study set out to test or expected, not a finding.\n"
             "C. Method: design, participants, measurements or procedures.\n"
             "D. Result: a finding of the study, including numbers and comparisons.\n"
             "E. Conclusion or interpretation drawn from the findings.")
ROLES = ["A", "B", "C", "D", "E"]


class Encoder:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(ENCODER)
        self.model = AutoModel.from_pretrained(ENCODER).cuda().eval()

    @torch.no_grad()
    def __call__(self, texts, bs=256):
        out = []
        for b in range(0, len(texts), bs):
            e = self.tok(texts[b:b + bs], padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
            h = self.model(**e).last_hidden_state
            v = (h * e["attention_mask"][..., None]).sum(1) / e["attention_mask"].sum(1, keepdim=True)
            out.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, 768))


def roles(tag, units):
    path = f"{OUT}/{tag}_roles.jsonl"
    if os.path.exists(path):
        return {r["uid"]: r["role"] for r in load_jsonl(path)}
    model, tok = load_model(MODEL)
    ev = [u for u in units if "row" not in u]
    p = letter_probs(model, tok, [chat(tok, ROLE_SYSTEM, ROLE_USER.format(context=u["context"] or "(none)", text=u["text"]))
                                  for u in ev], ROLES)
    out = [{"uid": u["uid"], "role": ROLES[int(np.argmax(q))], "p": [round(float(x), 3) for x in q]} for u, q in zip(ev, p)]
    dump_jsonl(out, path)
    del model
    torch.cuda.empty_cache()
    return {r["uid"]: r["role"] for r in out}


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--dataset", nargs="+", default=["test_v3", "ragtruth", "halubench"])
    par.add_argument("--top-sentences", type=int, default=3)
    args = par.parse_args()
    for tag in args.dataset:
        t0 = time.time()
        units = load_jsonl(f"{OUT}/{tag}_triples.jsonl")
        role = roles(tag, units)
        print(f"{tag}: roles {dict(zip(*np.unique(list(role.values()), return_counts=True)))}, {time.time() - t0:.0f}s",
              flush=True)
        nli, enc = NLI(), Encoder()
        flat = [(u, t) for u in units for t in u["triples"]]
        src = nli([(u["text"], tri_text(t)) for u, t in flat])
        for (u, t), q in zip(flat, src):
            t["ok"] = int(np.argmax(q)) == 0
        sents, edges, ans = {}, {}, []
        for u in units:
            if "row" in u:
                ans.append((u, [t for t in u["triples"] if t["ok"]]))
            elif role.get(u["uid"]) != "B":                      # drop aims / hypotheses
                sents.setdefault(u["ev"], []).append(u["text"])
                edges.setdefault(u["ev"], []).extend(dict(t, sent=u["text"]) for t in u["triples"] if t["ok"])
        # embeddings of every edge, sentence and answer triple
        e_txt = {e: [tri_text(t) for t in ts] for e, ts in edges.items()}
        all_txt = sorted({x for v in e_txt.values() for x in v} | {x for v in sents.values() for x in v} |
                         {tri_text(t) for _, ts in ans for t in ts})
        V = enc(all_txt)
        ix = {x: i for i, x in enumerate(all_txt)}
        pairs, slots, out = [], [], []
        for u, ts in ans:
            ev_e, ev_s = edges.get(u["ev"], []), sents.get(u["ev"], [])
            Ee = V[[ix[x] for x in e_txt.get(u["ev"], [])]] if ev_e else None
            Es = V[[ix[x] for x in ev_s]] if ev_s else None
            rec = {"row": u["row"], "n_kept": len(ts), "n_edges": len(ev_e), "n_sentences": len(ev_s), "triples": []}
            for t in ts:
                a = V[ix[tri_text(t)]]
                slot = {"triple": tri_text(t)}
                if ev_e:
                    se = Ee @ a
                    j = int(se.argmax())
                    slot.update(edge_sim=round(float(se[j]), 4), edge=tri_text(ev_e[j]))
                    pairs.append((tri_text(ev_e[j]), tri_text(t))); slots.append((slot, "edge_p"))
                if ev_s:
                    ss = Es @ a
                    top = np.argsort(-ss)[:args.top_sentences]
                    slot["sent_sim"] = [round(float(ss[j]), 4) for j in top]
                    slot["sent_p"] = []
                    for j in top:
                        pairs.append((ev_s[j], tri_text(t))); slots.append((slot, "sent_p"))
                rec["triples"].append(slot)
            out.append(rec)
        q = nli(pairs)
        for (slot, key), v in zip(slots, q):
            v = [round(float(x), 4) for x in v]
            if key == "edge_p":
                slot[key] = v
            else:
                slot[key].append(v)
        dump_jsonl(out, f"{OUT}/{tag}_match2.jsonl")
        print(f"{tag}: {sum(len(v) for v in edges.values())} edges kept (no aim/hypothesis), "
              f"{len(pairs)} NLI pairs, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
