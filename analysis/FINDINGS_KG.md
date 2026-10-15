# Knowledge-graph signal for the calibrator (2026-10-15)

User's idea: evidence -> triples -> knowledge graph; answer -> triples; compare with the
graph; the LLM verifier still checks every claim against the full evidence. Implemented
as an EXTRA calibrator signal (not a filter: triples lose details, see
`analysis/FINDINGS_TRIPLES.md`). Code: `code/kg_build.py`, `analysis/kg_eval.py`; jobs
181303866 (MedHallu, 75 SU) and 181303867 (RAGTruth + HaluBench). Results:
`analysis/kg_results.json`; outputs `output/kg/`.

## Method
1. Qwen3-8B with polarity rules (negation and hedges inside the relation) extracts triples
   from every evidence sentence (context: the two sentences before it) and every answer
   (context: the question).
2. An independent NLI model (DeBERTa-v3 MNLI/FEVER/ANLI) keeps a triple only if its source
   text entails it: 82% kept on MedHallu (18,771 / 22,901), 92% RAGTruth, 80% HaluBench.
3. Each answer triple is matched to the closest edge of its question's graph (SapBERT
   cosine of subject and object, either orientation); NLI(edge -> answer triple).
4. Features per answer: 1 - similarity (mean, max) = "nothing like it in the graph";
   max P(contradiction); mean 1 - P(entailment); flag for answers without usable triples.
   Logistic-regression calibrator, 5-fold grouped CV; paired bootstrap for ΔAUC.

## Results
| | MedHallu | RAGTruth | HaluBench |
|---|---|---|---|
| answers without usable triples | 21% | 45% | 70% |
| KG features alone (calibrated) | 0.701 | 0.474 | 0.572 |
| core3 | 0.941 | 0.783 | 0.855 |
| core3 + KG | 0.944 | 0.797 | 0.854 |
| ΔAUC [95% CI] | **+0.004 [+0.002, +0.006]** | +0.014 [−0.002, +0.031] | −0.001 [−0.003, +0.001] |

HaluBench medical subsets: CovidQA 0.953 -> 0.950, PubMedQA 0.935 -> 0.927.
Raw features: only "mean not entailed by the closest edge" carries signal (MedHallu 0.659);
"nothing like it in the graph" ≈ 0.51–0.53 and "max contradiction" ≈ 0.49–0.57.

## Why the graph adds so little (MedHallu diagnosis)
1. **Most answer triples have no close edge**: similarity ≥ 0.8 for only 12% (hallucinated)
   and 15% (correct) of answer triples. Answers summarise several sentences; they rarely
   restate one edge, so "missing from the graph" does not separate the classes.
2. **Edges from hypotheses and aims cause false contradictions.** Abstracts state hypotheses
   ("NNSP may improve myocardial perfusion", "targeted educational interventions would
   increase accruals") whose results were the opposite; a correct answer then contradicts
   the hypothesis edge. Triple extraction drops the "we hypothesised" framing.
   P(contradiction) > 0.5: 12.9% of hallucinated vs 8.8% of correct answer triples.
3. **Coverage**: short answers ("4", "Yes"; DROP, FinanceBench) and web passages (RAGTruth)
   give few or no triples.
4. Contradictions found in hallucinated answers are mostly real ("not increased" vs "might
   be increased"; "inversely related" vs "associated"), so the idea works where an answer
   restates one fact of a result sentence.

## Conclusion
As built, the graph adds a small significant gain on MedHallu (+0.004) and nothing
significant elsewhere; the zero-shot core3 calibrator already captures what the graph
sees. A faster extractor (e.g. a distilled BERT/T5) is not worth training until the
graph itself helps. Changes that could make it help, in order:
1. build edges only from result and conclusion sentences (PubMed sentence-role
   classifier), so hypotheses and background are not treated as findings;
2. match at the level of the evidence SENTENCE an edge came from, not only the edge;
3. skip answers that yield no triple instead of imputing.

## Version 2: the three fixes (2026-10-15, `code/kg_build2.py`, job 181313915, 9 min)
Reuses the version-1 triples. (1) Qwen3-8B labels each evidence sentence's role; edges from
aim/hypothesis sentences are dropped (MedHallu 937 of 9,322 sentences, HaluBench 648 of
16,172, RAGTruth 9). (2) Whole triples matched with a biomedical sentence encoder
(S-PubMedBert-MS-MARCO) instead of SapBERT on long phrases. (3) Each answer triple also
compared with its top-3 evidence sentences (NLI sentence -> triple).

| ΔAUC over core3 [95% CI] | MedHallu | RAGTruth | HaluBench |
|---|---|---|---|
| v1 (SapBERT edges) | +0.004 [+0.002, +0.006] | +0.014 [−0.003, +0.031] | −0.001 [−0.003, +0.001] |
| v2 edges (no hypotheses, sentence encoder) | +0.002 [+0.000, +0.003] | +0.010 [−0.006, +0.026] | −0.001 [−0.002, +0.001] |
| v2 sentences (answer triple vs top-3 sentences) | +0.003 [+0.001, +0.005] | +0.017 [+0.001, +0.036] | −0.000 [−0.002, +0.002] |
| v2 all | +0.003 [+0.001, +0.005] | +0.014 [−0.005, +0.032] | −0.001 [−0.004, +0.001] |

On answers that have usable triples only (refit on that subset): MedHallu best +0.005
(n=3,945), RAGTruth +0.013 n.s. (n=478), HaluBench +0.001 n.s. (n=598). HaluBench
medical subsets: no gain (CovidQA 0.953 -> 0.948–0.950; PubMedQA 0.935 -> 0.925–0.929).

## Final conclusion
The fixes did not help: every graph variant adds at most +0.004 on MedHallu, a borderline
+0.017 on RAGTruth (sentence matching, lower CI bound +0.001), and nothing on HaluBench,
even where triples exist. The reason is redundancy: core3 already checks every claim
against the full evidence with the LLM verifier (with evidence focus and numeric
reasoning); the graph re-does the same check with lossier units (triples) and a smaller
judge (DeBERTa NLI), so it carries almost no new information. Recommendation: do not
develop the graph further as a detection signal and do not train a BERT/T5 extractor;
if kept, use it only to explain a flagged answer (show the conflicting edge or sentence).

## External knowledge graph: coverage check (2026-10-15, `analysis/kg_coverage.py`, `analysis/kg_coverage.json`)
User's follow-up ideas: compare answer triples with an existing medical KG instead of an evidence
graph, or merge the evidence graph into an existing KG. First question: can an existing KG say
anything about our answers? PrimeKG (Harvard Dataverse doi:10.7910/DVN/IXA7BM, kg.csv 982 MB,
8.1 M edge rows, 129,312 nodes: genes, diseases, phenotypes, drugs, anatomy, ...) in
`data_kg/primekg/` (git-ignored). Medical data only. Linking = exact match of 1-5 word n-grams of
the triple's subject / object to node names (lower bound; no synonyms).

| | both ends linked | a PrimeKG edge connects them | answers with ≥1 edge |
|---|---|---|---|
| MedHallu (999 correct / 999 hallucinated) | 7.1% / 8.8% | **0.7% / 1.0%** | 1.2% / 1.5% |
| CovidQA (250 / 250) | 5.5% / 4.5% | **1.7% / 0.3%** | 0.8% / 0.4% |
| PubMedQA (250 / 250) | 15.0% / 10.3% | **3.0% / 1.1%** | 6.8% / 2.0% |

Most edges found are unrelated to what the triple claims ("magnesium sulfate increased CSF
magnesium" -> a drug-drug "synergistic interaction" edge); a few fit ("Chikungunya causes
headache" -> disease-phenotype edge).

**Conclusion.** A general KG stores generic relations (drug-indication, disease-phenotype,
gene-disease) without negation or study context, while our answers state study findings for
specific populations. Even with perfect synonym linking (say 3x the linked share) a KG edge
would exist for only a few percent of answer triples. Under the agreed definition an
external KG can only normalise entity names (merged graph, with each edge's source kept) and
cannot support or refute faithfulness. Not pursued for H. A drug-safety signal (interactions,
contraindications) for the Confidence module could still be useful for the agent's own
medication questions; these benchmarks contain too few drug-disease triples (1–3%) to test it.
OptimusKG (successor of PrimeKG) would not change the picture.
