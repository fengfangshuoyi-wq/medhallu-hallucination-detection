"""Can an existing medical knowledge graph (PrimeKG) say anything about our answers?

Feasibility check before using an external KG, either alone or merged with the
evidence graph (user's ideas, 2026-10-15). Medical data only: MedHallu test
(correct and hallucinated answers) and HaluBench CovidQA / PubMedQA answers,
using the answer triples already extracted by code/kg_build.py.

Linking: every 1-5 word n-gram of a triple's subject / object that equals a
PrimeKG node name (case-insensitive, >= 4 characters) is a mention. Exact
matching is precise but misses synonyms and abbreviations, so the numbers are
a lower bound on what entity linking could reach.

Reported per dataset and answer label:
  linked_s_and_o    both subject and object contain a KG concept
  edge_found        ... and some pair (concept in subject, concept in object)
                    is connected in PrimeKG (any relation)
  drug_or_disease   both ends link to a drug or disease node
  relations         which PrimeKG relations those edges carry
Output: analysis/kg_coverage.json
"""
import csv, json, os, re, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from paths import ROOT

KG = f"{ROOT}/data_kg/primekg/kg.csv"
SAFETY = {"drug", "disease"}


def ngrams(text, nmax=5):
    w = re.findall(r"[a-z0-9][a-z0-9\-']*", text.lower())
    for n in range(1, nmax + 1):
        for i in range(len(w) - n + 1):
            yield " ".join(w[i:i + n])


def main():
    name2nodes, ntype = defaultdict(set), {}
    adj = defaultdict(dict)
    with open(KG, newline="") as f:
        for r in csv.DictReader(f):
            for side in "xy":
                nid = f"{r[side + '_type']}:{r[side + '_id']}"
                ntype[nid] = r[side + "_type"]
                name = r[side + "_name"].lower().strip()
                if len(name) >= 4:
                    name2nodes[name].add(nid)
            a, b = f"{r['x_type']}:{r['x_id']}", f"{r['y_type']}:{r['y_id']}"
            adj[a][b] = r["display_relation"]
    print(f"PrimeKG: {len(ntype)} nodes, {len(name2nodes)} distinct names, "
          f"node types {Counter(ntype.values()).most_common()}", flush=True)

    def link(text):
        return {n for g in ngrams(text) for n in name2nodes.get(g, ())}

    rows_v3 = [json.loads(l) for l in open(f"{ROOT}/data_v3/test_v3.jsonl")]
    rows_hb = [json.loads(l) for l in open(f"{ROOT}/data_halubench/test.jsonl")]
    sets = {"MedHallu": ("test_v3", lambda i: rows_v3[i]["type"] in ("gt", "hallucinated"), rows_v3),
            "CovidQA": ("halubench", lambda i: rows_hb[i]["type"] == "covidQA", rows_hb),
            "PubMedQA": ("halubench", lambda i: rows_hb[i]["type"] == "pubmedQA", rows_hb)}
    report = {}
    for name, (tag, keep, rows) in sets.items():
        units = [json.loads(l) for l in open(f"{ROOT}/output/kg/{tag}_triples.jsonl")]
        stats = defaultdict(Counter)
        rels = Counter()
        examples = []
        for u in units:
            if "row" not in u or not keep(u["row"]):
                continue
            lab = rows[u["row"]]["completion"]
            st = stats[lab]
            st["answers"] += 1
            any_edge = False
            for t in u["triples"]:
                st["triples"] += 1
                S, O = link(t["s"]), link(t["o"])
                if S and O:
                    st["linked_s_and_o"] += 1
                    hits = [(a, b, adj[a].get(b) or adj[b].get(a)) for a in S for b in O if a != b
                            and (b in adj[a] or a in adj[b])]
                    if hits:
                        st["edge_found"] += 1
                        any_edge = True
                        rels.update(h[2] for h in hits)
                        if len(examples) < 4:
                            examples.append({"triple": f"{t['s']} | {t['r']} | {t['o']}",
                                             "kg_edges": [f"{a} -[{r}]- {b}" for a, b, r in hits[:3]]})
                    if any(ntype[a] in SAFETY for a in S) and any(ntype[b] in SAFETY for b in O):
                        st["drug_or_disease_both_ends"] += 1
            st["answers_with_an_edge"] += any_edge
        report[name] = {
            lab: {**dict(st),
                  "share_linked": st["linked_s_and_o"] / max(1, st["triples"]),
                  "share_edge_found": st["edge_found"] / max(1, st["triples"]),
                  "share_drug_disease": st["drug_or_disease_both_ends"] / max(1, st["triples"]),
                  "share_answers_with_an_edge": st["answers_with_an_edge"] / max(1, st["answers"])}
            for lab, st in stats.items()}
        report[name]["relations"] = dict(rels.most_common(12))
        report[name]["examples"] = examples
        print(f"\n== {name}")
        for lab, v in report[name].items():
            if isinstance(v, dict) and "triples" in v:
                print(f"  {lab:<17} answers {v['answers']}, triples {v['triples']}: both ends linked "
                      f"{v['share_linked']:.1%}, KG edge found {v['share_edge_found']:.1%}, drug/disease both ends "
                      f"{v['share_drug_disease']:.1%}; answers with >=1 KG edge {v['share_answers_with_an_edge']:.1%}")
        print("  relations:", report[name]["relations"])
        for e in examples:
            print("   ", e)
    json.dump(report, open(f"{ROOT}/analysis/kg_coverage.json", "w"), indent=2)


if __name__ == "__main__":
    main()
