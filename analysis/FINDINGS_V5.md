# v5: fine-tuned claim verifier with medical counterfactual data (2026-10-15)

Only the claim-verification step is fine-tuned (evidence + one claim →
supported / contradicted / not mentioned); extraction and the rest of the
pipeline keep the untuned Qwen3-8B. Hallucination = contradicted or not
mentioned (evidence assumed correct). Code: `code/v5_counterfactual.py`,
`code/v5_prepare.py`, `code/v5_filter_c.py`, `jobs/v5_train.pbs`,
`analysis/v5_eval.py`. Results: `analysis/v5_results.json`,
`analysis/v5_raw_verifier_auc.json`, data checks `analysis/v5_cf_probe.json`,
`analysis/v5_cf_filter.json`, sample `analysis/v5_cf_sample.md`.

## Data
- 3,300 MedHallu training abstracts (pqa_artificial; no overlap with any test set). One
  result sentence each → faithful claim + one-fact edit (number, direction, population,
  negation, overstatement); both paraphrased with the same prompt; 3,175 parsed.
- Label-agnostic checks (paraphrase keeps meaning, edit changes it): 2,313 kept.
- **Shortcut fixes.** First version: claim-only classifier A vs B AUC 0.646 (overstatement
  0.82, negation 0.69) and "not mentioned" solvable by word overlap (AUC 0.997; real
  RAGTruth labels: 0.81).
  - Cue balancing: drop abstracts whose false claim adds a negation / strength word until
    those words are equally frequent in A and B (−465 abstracts) → claim-only A vs B 0.58.
  - "Not mentioned" from the same abstract with the source sentence removed (hard negative)
    when no remaining sentence may restate it, else a related abstract.
  - A manual check found remaining sentences that restate the finding in other words
    (e.g. "Neither individual student performance nor grouped scores differed"). The untuned
    verifier scored every C example: 501 of 1,848 (44% of the hard negatives) were read as
    supported or contradicted and their abstracts dropped. Bias accepted: kept C examples
    are ones the untuned model already reads as not mentioned.
- Final: 1,347 abstracts → 3,642 training examples (1:1:1); mixes `full` = RAGTruth claims
  7,590 + counterfactual 3,642; `cf` = counterfactual only. After filtering: claim-only
  A vs C 0.53, word-overlap A vs C 0.976.

## Training
LoRA r=16, 1 epoch, lr 1e-4, batch 4 × 4, as MED-64. Job 181269904 (dgxa100), 2 h 12 min
including filtering, two trainings and re-verification of the three test sets, 158 SU.
Re-verification used the full evidence, no evidence focus, no numeric reasoning.

## Results
**Verifier alone** (same claims, direct verdict, no focus; AUC of mean unsupported log-odds):

| verifier | trained on | MedHallu | RAGTruth | HaluBench |
|---|---|---|---|---|
| zero-shot | – | **0.919** | 0.715 | 0.742 |
| MED-64 | RAGTruth | 0.886 (unseen) | 0.842 (seen) | 0.690 (unseen) |
| v5full | RAGTruth + counterfactual | 0.913 (source seen) | 0.846 (seen) | **0.743** (unseen) |
| v5cf | counterfactual only | 0.870 (source seen) | **0.792 (unseen)** | 0.692 (unseen) |

**Calibrated** (5-fold grouped CV; core3 = base score + zero-shot mean + reasoned max;
ΔAUC with 95% paired bootstrap interval over question groups):

| | MedHallu | RAGTruth | HaluBench |
|---|---|---|---|
| core3 | 0.941 | 0.783 | 0.855 |
| core3 + MED-64 | 0.942 (+0.001 [0.000, 0.003]) | 0.890 (+0.106, seen) | 0.860 (+0.005 [0.001, 0.010]) |
| core3 + v5full | 0.942 (+0.002 [0.001, 0.003]) | 0.884 (+0.101, seen) | 0.854 (−0.000 [−0.002, 0.001]) |
| core3 + v5cf | 0.941 (+0.000 [−0.001, 0.001]) | **0.835 (+0.052 [0.026, 0.079]), unseen** | 0.858 (+0.003 [−0.001, 0.007]) |

HaluBench medical subsets: no gain (CovidQA core3 0.953 vs 0.946 / 0.933; PubMedQA 0.935 vs
0.935 / 0.934 for +v5full / +v5cf).

## Findings
1. **Counterfactual data removes MED-64's generalisation loss.** Fine-tuning on RAGTruth
   alone dropped unseen HaluBench from 0.742 to 0.690 and MedHallu from 0.919 to 0.886.
   Adding the medical counterfactuals (v5full) keeps the in-domain RAGTruth gain
   (0.715 → 0.846) and returns HaluBench to the zero-shot level (0.743), MedHallu 0.913.
2. **Fine-tuning does not beat the zero-shot verifier on unseen data,** with one exception:
   v5cf, trained only on medical counterfactuals, transfers to RAGTruth (verifier 0.715 →
   0.792; calibrated +0.052, interval excludes 0). It does not transfer to HaluBench and is
   worse than zero-shot on MedHallu (0.870), whose hallucinations are mostly misread
   questions rather than unsupported claims.
3. **Calibrated pipeline:** adding v5 to core3 changes nothing on HaluBench or MedHallu.
   The deployable default stays core3 (zero-shot); v5full is the fine-tuned component that
   does not hurt unseen data and helps where in-domain claim labels exist.

## Limitations
- One seed, one epoch; no hyper-parameter search.
- Re-verification without evidence focus or numeric reasoning (zero-shot core3 uses both),
  so the raw-verifier table above compares like with like, the calibrated table does not.
- The C-label filter keeps examples the untuned model already reads as not mentioned.
- MedHallu "source seen": v5 saw pqa_artificial abstracts, the test is pqa_labeled.

## Does v5 read the evidence? (2026-10-15, `code/v5_lime.py`, `analysis/v5_lime.json`)
| | zero-shot | v5full | v5cf |
|---|---|---|---|
| held-out counterfactual val (399; abstracts never trained on): 3-class accuracy | 87.5% | 95.2% | **97.7%** |
| ... contradicted (one-fact edits) | 63.9% | 91.0% | 94.7% |
| A/B claims with another abstract as evidence -> predicted "not mentioned" | 100% | 100% | 100% |
| 600 real MedHallu test claims: predicted supported with their own evidence | 49% | 35% | 18% |
| ... still supported after swapping in another question's abstract | 0.3% | 0% | 0% |
| LIME (60 real claims, 300 perturbations): share of weight on evidence words | 0.875 | 0.866 | 0.869 |
| ... share of evidence weight on the best-matching sentence (chance 0.155) | 0.158 | 0.161 | 0.163 |
| ... LIME R2 | 0.91 | 0.92 | 0.91 |

- **All verifiers depend on the evidence**: swapping it turns every supported or contradicted
  claim into "not mentioned". v5 did not learn a claim-wording shortcut.
- **Fine-tuning taught one-fact edits**: contradicted accuracy 64% -> 91-95% on held-out
  counterfactuals (same generation process as training, so an in-distribution test).
- **v5 is much stricter on real MedHallu claims** (supported 49% -> 35% / 18%). MedHallu
  correct answers are author conclusions that often go beyond the abstract body; under the
  strict definition such claims are "not mentioned". Without claim-level labels this cannot be
  split into correct vs over-strict; it explains the lower raw AUC of v5cf on MedHallu (0.870).
- **Word-level LIME is again uninformative**: the weight on the best-matching evidence sentence
  equals chance for every model, although the fits are good (R2 0.91). The swap test, not LIME,
  is the evidence that the verifiers read the evidence.
