# Week 9: claim-level (triple) hallucination detection with probability output

Team framing: Reasoning f(Q,E) → (R,A); **Hallucination (E,R,A) → H**;
Confidence g(Q,E,R,A,S) → C. H is one of Confidence's signals S, so the
module outputs a **probability** per answer and per claim, not a yes/no.

## Pipeline (`code/claims_run.py`)
1. **Extract** atomic claims from the answer (and reasoning, if given): claim
   sentence + triple (subject, relation, object) + qualifiers (population,
   comparison, value/unit, time), negation, hedging. The extractor sees the
   question and answer only, never the evidence.
2. **Round trip**: drop claims the answer (with its question) does not state
   (catches extractor distortions, e.g. ASH rewritten as NASH).
3. **Verify** each claim against the evidence: P(supported / contradicted /
   not mentioned) from the next-token distribution in one forward pass (no
   verbalised "70%" — those are poorly calibrated).
4. **Numeric claims**: reason-then-score (write a ≤6-line calculation, then
   score the verdict) averaged with the direct verdict.
5. **Factuality** (separate output): P(true / false / unsure) without evidence,
   so Confidence can tell "unfaithful but true" from "fabricated".
6. **Optional evidence focusing**: most relevant evidence sentences first.
7. **Aggregate + calibrate** (`analysis/claims_eval.py`): answer score = least-
   supported claim (log-odds); calibrator fitted with **5-fold grouped
   cross-validation** (groups = source question/document); all reported
   numbers are out-of-fold.

## Iterations (pilot ≈ 200 answers per set; full-set numbers below)
| round | change | effect |
|---|---|---|
| 0 | first end-to-end run | RAGTruth JSON parse only 34%; probabilities saturated at 0/1; extractor changed meaning; factuality judged study results "false" |
| 1 | log-odds scores, copy-wording + round trip, "unsure" for study claims, 1024-token tolerant JSON | parse 34→82%; MedHallu pilot 0.77→0.85 |
| 2 | question in round trip; numeric reason-then-score | HaluBench DROP 0.57→0.81, FinanceBench 0.58→0.78 (pilot) |
| 2b | average direct + reasoned views (reasoned alone over-flags author-written conclusions) | best average across sets |
| 3 | evidence focusing | RAGTruth +0.024, CovidQA +0.025, MedHallu −0.02: small, dataset-dependent |
| 3 | fine-tuned claim verifier, **5-fold grouped CV** on RAGTruth train (23k span-aligned claims) | in-domain CV: claim AUC 0.738±0.015 → **0.878±0.015**, answer AUC 0.666 → 0.858; but **worse on unseen data** (below) |
| – | tried and rejected: drop meta-claims ("passages do not say…"), max→mean/top-k aggregation, down-weight "not mentioned", factuality-scaled risk | no gain or worse |

Pilot numbers were optimistic (RAGTruth pilot 0.875 vs full 0.755), so full-set
results are also reported **excluding the pilot rows**; they match within 0.02.

## Final results (AUC; full test sets)
| | MedHallu (4995) | RAGTruth QA (875) | HaluBench (2000, unseen) |
|---|---|---|---|
| answer-level untuned base | 0.925 | 0.719 | 0.715 |
| answer-level v4 (Week 8) | 0.997¹ | 0.936¹ | 0.775 |
| **claims, zero-shot** (no labels) | 0.869 | 0.779 (focus) | **0.827** (focus) |
| claims + base, **fused zero-shot** (no labels) | **0.929** | **0.791** | 0.809 |
| claims + base, 5-fold CV calibrated | 0.941 | 0.786 | **0.863** |
| ↳ calibration error (ECE) | 0.025 | 0.025 | 0.021 |
| claims, fine-tuned verifier (RAGTruth) | 0.828 | 0.876¹ | 0.780 |

¹ in-domain: trained on that dataset's training split.

HaluBench by subset (claims + focus, zero-shot vs v4): DROP 0.766 vs 0.504,
FinanceBench 0.745 vs 0.688, PubMedQA 0.893 vs 0.902, CovidQA 0.931 vs 0.980.

## Conclusions
1. **Zero-shot claim checking transfers best.** On the unseen benchmark it
   beats every fine-tuned answer-level model (0.827 vs 0.775 for v4), mainly
   by fixing numeric claims (DROP 0.50 → 0.77).
2. **Fine-tuning again does not transfer**: the CV-validated claim verifier
   gains +0.14 AUC inside RAGTruth but loses on HaluBench (−0.05) and MedHallu
   (−0.04). Same lesson as Week 8, now at claim level.
3. **Claim-level and answer-level are complementary.** Strict claim checking
   flags author generalisations in MedHallu ground truths (not in the
   abstract); holistic answer-level judgement tolerates them. Summing their
   z-scores, with no labels, gives the best label-free result on two of three
   sets.
4. **Calibration makes the probability usable**: zero-shot scores rank well
   but are mis-calibrated (ECE 0.16–0.29); 5-fold grouped CV calibration
   brings ECE to ≈0.02, which is what the Confidence module needs.

## Recommendation / interface for Confidence (Chajie)
Output, per answer: p_hallucination (calibrated), the zero-shot claim score
and the answer-level score as separate signals, and per claim: text, triple,
qualifiers, P(supported/contradicted/not mentioned), P(false), numeric work.
Let the Confidence calibrator combine the signals with a small labelled set
from our own agent (5-fold grouped CV), rather than fine-tuning a verifier.

## Limits
Single base model (Qwen3-8B) for extraction, verification and paraphrase;
English only; MedHallu "ground truth" is the paper's own conclusion and can go
beyond the provided abstract; reasoning R not tested (datasets have none).
Cost: ≈2.5–6 s GPU per answer (extraction dominates); full runs ≈ 4 GPU-h.

## Addendum: accuracy, medical-only evidence, CovidQA (2026-10-07)

### Accuracy (`analysis/accuracy_table.py`)
"cv" = logistic calibrator and decision threshold fitted on four folds,
applied to the fifth (5-fold grouped CV, out-of-fold numbers only).

| | HaluBench (unseen) acc, default → cv | MedHallu original (50/50) acc, default → cv | RAGTruth (18% H) balanced acc, default → cv |
|---|---|---|---|
| untuned base | 62.1% → 64.0% | 72.0% → 83.1% | 68.3% → 68.1% |
| v4 (Week 8) | 66.7% → 70.0% | 98.3% → 98.2%¹ | 83.5% → 86.8%¹ |
| claims, zero-shot | **77.0% → 80.3%** | 75.5% → 81.9% | 69.6% → 72.4% |
| claims + answer-level fused | – → 80.5% | – → 85.4% | – → 72.7% |

¹ in-domain for v4. On RAGTruth, always answering "not hallucinated" already
gives 81.7% accuracy, hence balanced accuracy. The untuned base ranks well
(MedHallu AUC 0.903) but over-flags (P(H) > 0.5 for 71% of answers, true rate
50%): threshold 0.5 gives 72.0%, threshold 0.7 gives 83.9%. AUC is therefore
the primary metric for comparing detectors; calibrated accuracy for deployment.

### Medical-only evidence is weaker than the headline
Most of the HaluBench gain comes from the non-medical numeric subsets (DROP,
FinanceBench). On the unseen **medical** subsets the claim pipeline does not
beat v4: CovidQA 0.931 vs 0.980, PubMedQA 0.893 vs 0.902 (AUC). A medical-only
claim of improvement needs an unseen medical benchmark (candidates: HealthVer,
SciFact — check for structural shortcuts first — FactPICO, our own agent's
answers).

### Why CovidQA trails v4
1. Dataset shortcut: every correct CovidQA answer is a verbatim span of the
   passage, against 24% of hallucinated ones; the rule "not a verbatim span →
   hallucinated" alone reaches AUC 0.882. v4's 0.98 likely benefits from it.
2. Real weakness of claim extraction on list answers (median 7 words, 74% start
   mid-sentence): the question's predicate is copied onto each item ("diabetes
   *most profoundly* influenced MERS outcomes"), which the evidence does not
   support item by item. 8 of 250 correct answers are strongly over-flagged.
   Fix to try: keep list answers as one joint claim and do not copy superlatives
   from the question.

### Known limitation of claim checking
It checks whether each claim is supported by the evidence, not whether the
answer addresses the question; "misinterpretation of the question" (76% of
MedHallu hallucinations) is better caught by answer-level judgement, which is
why fusing the two helps.
