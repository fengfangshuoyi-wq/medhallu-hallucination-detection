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
