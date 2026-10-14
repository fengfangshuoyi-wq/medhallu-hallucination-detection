# LIME on the answer-level detectors (2026-10-14)

Job 181136829 (gpuhopper, 42 min, 63.6 SU). Code: `code/lime_explain.py`,
`analysis/lime_report.py`. Outputs: `output/lime/answerlevel.jsonl`,
`analysis/lime_results.json`, `analysis/figs/lime_evidence_share.png`,
`analysis/figs/lime_example.png`.

## Setup
- 100 MedHallu test answers (test_v3 original slice): 50 questions × {correct, hallucinated}.
- Models: untuned Qwen3-8B (base), v1 (Week 7), v4 (Week 8); one base + PEFT adapters.
- Score: logit("Hall") − logit("Not") at the last position, training prompt format.
- LIME (`lime.lime_base.LimeBase`): features = every word of the answer and of the evidence;
  500 perturbations per example (random word drops); kernel sqrt(exp(−d²/25²)).

## Results
| model | evidence share of \|weight\| | answer / evidence weight per word | style-lexicon share of answer weight | LIME R² |
|---|---|---|---|---|
| base | 77.2% | 2.03 | 1.1% | 0.82 |
| v1 | 75.5% | 2.26 | 1.7% | 0.88 |
| v4 | 76.7% | 2.10 | 1.8% | 0.86 |

Words most often pushing towards "Hallucinated" are similar for all three models:
"significantly" / "significant", "due", "primarily", and citation-like tokens
("Smith", "2020").

## Findings
1. **The expected difference does not appear.** We expected v1 (style shortcut, Week 8)
   to put the least weight on the evidence. All three models put 76–77% of the LIME
   weight on evidence words; v1's per-word answer weight is only slightly higher
   (2.26 vs 2.03 base, 2.10 v4), with 100 examples and no confidence interval. This is
   not evidence of a difference.
2. **The evidence-share metric is dominated by length.** Answer words weigh about 2× as
   much as evidence words per word in every model, but the evidence has about 6–7×
   as many words (implied by the two numbers above), so its share is ~77% regardless.
3. **The style lexicon gets 1–2% of the answer weight in every model.** Word-level
   perturbation does not isolate the Week 8 style shortcut, which is likely holistic
   (register, structure) rather than carried by single words; dropping words also
   breaks fluency, to which all models react.
4. **Citation-like tokens push towards "Hallucinated" in all models, including base.**
   MedHallu's generated hallucinations often contain fabricated citations. Under the
   agreed definition (hallucination = not supported by the evidence) a citation that the
   evidence does not contain is unsupported content, so this is not purely style.
5. LIME R² is 0.82–0.88, so the local linear fits are adequate; the null result is not
   caused by poor fits.

## Conclusion
Word-level LIME does not reproduce the Week 8 shortcut. The behavioural tests of
Week 8 remain the evidence for it (answer-only naive Bayes 91%; v1 without evidence
88%; v1 recognises swapped real answers only 63.5% vs 100% for base). LIME is
reported as an honest null result and used only to illustrate single examples, not
as evidence for or against the shortcut.
