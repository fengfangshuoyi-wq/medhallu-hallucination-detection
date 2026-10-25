# Triple extraction: Qwen3-8B vs OpenIE6 (BERT) (2026-10-15)

Question: can triples be extracted fast and accurately (e.g. with BERT) for a
knowledge-graph check of answers against evidence? Requirement: a triple may lose
details but must never contradict its source (no dropped "not", "may").

Code: `code/triples_compare.py`; jobs `jobs/triples_qwen.pbs`, `jobs/triples_openie6.pbs`,
`jobs/triples_score.pbs`. Results: `analysis/triples_compare.json`,
`analysis/triples_negation_check.json` (`analysis/triples_negation_check.py`). Outputs in `tmp/triples/`.

## Setup
- 100 MedHallu test questions: correct + hallucinated answer (200 answers) and the
  evidence abstract split into 903 sentences; 1,103 text units.
- **Qwen3-8B**, one-shot JSON prompt with rules: negation and hedges must stay inside the
  relation, keep comparison direction, qualifiers in "qual", pronouns resolved from context
  (question for answers, abstract for evidence sentences). Prompt 1 also said "return [] if
  the text states no fact"; Qwen then returned nothing for 58% of evidence sentences, so the
  rule was replaced (prompt 1 kept as `qwen_prompt1`).
- **OpenIE6** (Kolluru et al., 2020; BERT-base extractor + BERT-large coordination splitter),
  pretrained models from the authors, no rescoring, on CPU.
- **Judge**: an independent NLI model (DeBERTa-v3-base MNLI/FEVER/ANLI) decides whether the
  source text entails, is neutral to, or contradicts each triple read as "s r o". It is not
  one of the two extractors, but it makes mistakes of its own (see below).

## Results
| | Qwen3-8B (prompt 2) | OpenIE6 (BERT) |
|---|---|---|
| triples (per text unit) | 1,543 (1.4) | 4,100 (3.7) |
| units with ≥1 triple | 82% | 98% |
| source entails triple (NLI) | **88.3%** | 85.8% |
| neutral | 8.9% | 3.9% |
| **triple contradicts source (NLI)** | **2.8%** | **10.3%** |
| triples from negated sources that drop the negation word | 142 of 289 | 333 of 564 |
| ... of which NLI says contradict the source | **3 (2%)** | **26 (8%)** |
| hedge word kept when the source hedges | 47% | 42% |
| time for 1,103 units | 605 s on 1 H200 GPU | ≈1,200 s on 8 CPU cores (incl. loading) |

Most triples that "drop" a negation word come from sentences where the negation belongs
to another clause, so the keyword rate overstates the problem; the NLI column is the
better measure.

## Findings
1. **OpenIE6 contradicts its source about 3.7× as often as Qwen (10.3% vs 2.8%).** Many
   OpenIE6 triples are broken fragments ("those had a household smoking ban (p<.02");
   for the user's requirement (lossy is fine, contradiction is not) Qwen with polarity
   rules is clearly safer.
2. **OpenIE6 covers more**: 98% of units and 3.7 triples per unit, versus 82% and 1.4 for
   Qwen, which still returns nothing for 21% of evidence sentences.
3. **Speed is not a real advantage here**: OpenIE6 needed ~20 min on 8 CPU cores, Qwen
   10 min on one GPU; OpenIE6 would be faster on a GPU, but it is not "instant" either,
   and its setup is fragile (Python 3.7, transformers 2.6.0, offline model caches).
4. Hedges are lost often by both (keyword rate 42–47%).
5. The NLI judge is imperfect: "They were given genuine acupuncture" (three-arm trial) was
   judged a contradiction although it is only incomplete. Numbers are approximate; a manual
   check of ~50 triples per system would firm them up.

## Implication for the knowledge-graph idea
Building the evidence graph with OpenIE6 would put about one contradicting edge in ten
into the graph; Qwen with polarity rules keeps that near 3%, at lower coverage. If the
graph is used, it should be an extra calibrator signal (not a filter in front of the LLM
verifier), and the extraction should use the polarity rules plus an entailment check per
triple (drop triples the source does not entail).

## Environment
OpenIE6 lives in `tools/openie6` (Python 3.7.4 venv, torch 1.4 CPU, transformers 2.6.0; run.py
patched to import rescoring lazily). The venv was packed into `tools/openie6/venv.tar` and
removed to return ~21k inodes; restore with `cd tools/openie6 && tar -xf venv.tar`.
Offline caches: `tools/openie6/data/pretrained_cache` (BERT weights), `tmp/xdg_cache`
(tokenizers), `tools/nltk_data`.
