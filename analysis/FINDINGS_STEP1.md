# Step 1 (answer-level judgment): fine-tuning, zero-shot variants, honest evaluation (2026-10-25)

Medical data only: MedHallu test_v3 (4,995 answers; v1-v4 were trained on MedHallu training
data, so MedHallu is **in-distribution** for them), HaluBench CovidQA (500) and PubMedQA (500),
unseen by every model. Hallucination = the evidence contradicts the answer or does not
mention it (evidence assumed correct). All scores come from Qwen3-8B (untuned unless stated).

core3 = untuned answer-level margin ("base", fine-tuning prompt format) + mean unsupported
claim log-odds + worst numeric claim (reason-then-score); logistic-regression calibrator.
Code: `analysis/step1_eval.py` (all comparisons, → `step1_eval.json`), `analysis/label_budget.py`
(→ `label_budget.json`), `code/zs_round2.py`, `code/reasoned_judge.py`, `code/revise_check.py`,
`code/v6_answer_cf.py`, `code/v7_chat_data.py`.

## Evaluation protocol
- **Per-set CV** (as before): 5-fold grouped CV, calibrator fitted on labels of the same set.
- **Leave-one-dataset-out (LODO, new)**: calibrator fitted on the other two medical sets (equal
  weight per set) and applied to the third without any of its labels. This is what deploying
  on the agent looks like before any of its answers are labelled.
- Paired bootstrap over question groups for ΔAUC 95% CI (vs core3, per-set CV).
- Pre-registered comparisons, fixed before their results existed: core3 + v4 / + v6 / +
  reasoned (morning), + direct4, core3 [num2] (10:40), + revise (10:50), + v6b (11:10), + v7
  (11:40). Everything else is exploratory.

## Results (AUC / accuracy at p = 0.5)

| | MedHallu CV | CovidQA CV | PubMedQA CV | MedHallu LODO | CovidQA LODO | PubMedQA LODO |
|---|---|---|---|---|---|---|
| core3 | 0.941 / 0.870 | 0.952 / 0.896 | 0.935 / 0.868 | 0.939 / 0.848 | 0.939 / 0.834 | 0.937 / 0.832 |
| **zero-shot** | | | | | | |
| + direct4 (pre-reg.) | **0.954** / 0.890 | **0.964** / 0.912 | 0.938 / 0.872 | 0.950 / 0.862 | 0.959 / 0.842 | 0.939 / 0.840 |
| Δ CI | [+0.010, +0.017] | [+0.005, +0.020] | [−0.002, +0.009] | | | |
| + reasoned (pre-reg.) | **0.950** / 0.883 | 0.955 / 0.902 | 0.940 / 0.866 | 0.947 / 0.861 | 0.944 / 0.858 | 0.943 / 0.846 |
| Δ CI | [+0.007, +0.013] | [−0.003, +0.010] | [−0.002, +0.013] | | | |
| + direct4 + reasoned (expl.) | 0.956 / 0.893 | 0.962 / 0.900 | 0.941 / 0.868 | 0.952 / 0.863 | 0.955 / 0.848 | 0.941 / 0.840 |
| core3 [num2] (pre-reg.) | 0.940 / 0.871 | 0.949 / 0.890 | 0.938 / 0.868 | 0.939 / 0.847 | 0.936 / 0.832 | 0.939 / 0.834 |
| + revise (pre-reg.) | 0.944 / 0.878 | 0.951 / 0.886 | 0.934 / 0.868 | 0.942 / 0.856 | 0.942 / 0.846 | 0.938 / 0.850 |
| **fine-tuned** | | | | | | |
| + v4 (pre-reg.) | 0.997 / 0.976 * | **0.979** / 0.926 | 0.941 / 0.868 | 0.993 / 0.939 * | 0.974 / 0.922 | 0.928 / **0.780** |
| + all 6 adapters (expl.) | 0.998 / 0.985 * | 0.980 / 0.936 | 0.949 / 0.872 | 0.988 / 0.920 * | 0.967 / 0.898 | 0.921 / **0.726** |
| + v7 (v4 data, chat format; pre-reg.) | 0.997 / 0.977 * | 0.980 / 0.930 | 0.939 / 0.872 | 0.993 / 0.930 * | 0.975 / 0.922 | 0.909 / 0.692 |
| **+ v6** (answer-level counterfactuals; pre-reg.) | 0.995 / 0.970 * | **0.983** / 0.934 | **0.963 / 0.906** | 0.993 / 0.941 * | **0.984** / 0.924 | **0.963 / 0.908** |
| Δ CI | | [+0.020, +0.045] | [+0.017, +0.040] | | | |
| **+ v6b** (v6 + supported additions; pre-reg.) | 0.994 / 0.965 * | 0.980 / 0.926 | **0.965 / 0.918** | 0.992 / 0.937 * | 0.980 / 0.924 | **0.967 / 0.918** |
| Δ CI | | [+0.017, +0.040] | [+0.018, +0.044] | | | |
| + v6 + v6b (expl.) | 0.995 / 0.971 * | 0.984 / 0.938 | 0.967 / 0.918 | 0.993 / 0.940 * | 0.982 / 0.926 | 0.964 / 0.918 |
| + v8 (v6b + swap edits, style-matched additions; pre-reg.) † | 0.994 / 0.965 * | 0.984 / 0.936 | 0.966 / 0.918 | 0.992 / 0.940 * | 0.985 / 0.922 | 0.968 / 0.922 |

\* in-distribution (v4, v6, v6b, v7, v8 and the other adapters were trained on MedHallu training data).
† v8 was designed from the HaluBench test errors, so its HaluBench test numbers are optimistic; the holdout is its check.
Adding direct4 / reasoned on top of v6b adds nothing (PubMedQA 0.964 / 0.964).

## Findings
0. **Answer-level counterfactuals (v6 / v6b) are the largest robust gain.** Minimal edits of
   author-written conclusions from MedHallu *training* abstracts (one fact changed, or one
   unsupported detail added), mixed with v4's data, fix the PubMedQA weakness of v4: alone
   0.961 / 0.965 vs v4 0.905 and untuned 0.919; with the calibrator fitted elsewhere (LODO)
   PubMedQA 0.963 / 0.908 (v6) and 0.967 / 0.918 (v6b) vs v4 0.928 / 0.780. At its own
   threshold v6 flags 77% of PubMedQA hallucinations (v4: 39%) with 2% false alarms (v4: 1%).
   - **They read the evidence** (`code/behaviour_auc.py`, AUC on HaluBench): PubMedQA v6 0.961
     → 0.508 without evidence → 0.468 with another question's evidence (flags 95%); v6b 0.965
     → 0.437 / 0.518 (flags 98%); CovidQA v6 0.984 → 0.580 / 0.562. The answer-only cue in
     v6's fabricate data did not carry over to HaluBench; v6b (length cue removed) is as good.
   - Caveat: v6's edits mirror how HaluBench built its PubMedQA hallucinations (perturbed
     author answers), so part of the gain may be construction match. Different abstracts and
     a different editing model, and the behaviour tests show evidence use.
   - Hard single-term swaps remain mostly missed (3 of 10 inspected flagged by v6).
   - Non-medical reference: RAGTruth QA 0.931 (v4 0.936), DROP / FinanceBench unchanged.
   - **v7** (v4's data in the chat format) does not help: PubMedQA alone 0.882, LODO 0.909 /
     0.692. The data, not the prompt format, made the difference.
   - **Confirmed on an untouched holdout** (`analysis/holdout_eval.py`, pre-registered and
     committed before its scores existed, commits 52c4be7 / c9028a8; `holdout_eval.json`):
     the HaluBench CovidQA (500) and PubMedQA (266) rows not in the test sample, never looked
     at. Calibrator fitted on the three existing medical test sets, no holdout label used
     (note: those include CovidQA / PubMedQA test, so this checks new questions from known
     sources, not a new source):

     | holdout | core3 | + v4 | + v6 | **+ v6b** | zero-shot (+ direct4 + reasoned) |
     |---|---|---|---|---|---|
     | CovidQA AUC / acc | 0.938 / 0.852 | 0.977 / 0.918 | 0.983 / 0.932 | **0.982 / 0.930** | 0.957 / 0.886 |
     | PubMedQA AUC / acc | 0.929 / 0.838 | 0.945 / 0.853 | 0.980 / 0.921 | **0.985 / 0.940** | 0.943 / 0.861 |

     PubMedQA: v6b vs v4 ΔAUC [+0.022, +0.060], vs core3 [+0.034, +0.082]; false alarms 4%,
     recall 92%. CovidQA: v6b vs v4 [+0.000, +0.010], vs core3 [+0.029, +0.060]. v6b alone:
     PubMedQA 0.986 (v4 0.909, untuned 0.903), CovidQA 0.978. In-set CV gives the same order.
   - **v8** (pre-registered vs v6b on the holdout, commit c9028a8): v6b's design + "swap" edits
     (one term replaced by a related one, 578 pairs), fabricated and supported additions both
     written as result sentences, an "addition" cue balanced, 2,756 training pairs (v6b 2,151).
     Cleaner data: answer-only probe 0.660 overall (v6b 0.736), fabricate 0.828 (0.921), swap
     0.534. Holdout: CovidQA 0.981 / 0.934, PubMedQA 0.986 / 0.947; vs v6b ΔAUC [−0.004, +0.002]
     and [−0.005, +0.008] → **no difference**. It leans less on the answer text (MedHallu
     answer-only accuracy 0.797 vs v6b 0.843; HaluBench PubMedQA without evidence AUC 0.369,
     with another question's evidence 0.497, flags 98%). RAGTruth (reference) 0.932.
1. **Prompt format of the untuned judge matters most among zero-shot changes.** The untuned
   step-1 score read the fine-tuning prompt format. Four chat-format single-letter prompts with
   the definition stated (evidence first; letters swapped; question first; "does it state
   anything unsupported"), averaged (direct4): alone MedHallu 0.954 vs 0.925, CovidQA 0.947 vs
   0.865, PubMedQA 0.921 vs 0.919. In the calibrator significant on MedHallu and CovidQA, and
   not worse anywhere under LODO. Cost: 4 forward passes per answer (~2 min per 1,000 answers
   on one H200).
2. **Reason-then-verdict judge** (≤ 8 lines, then A/B): alone worse (verdicts saturate near
   ±20 log-odds), in the calibrator +0.009 on MedHallu (significant), not significant on
   HaluBench, small gains under LODO. It caught 4 of 7 inspected single-term swaps (single vs
   multiple target, tumour vs stromal compartment, prognosis vs diagnosis, ICAM-1 vs VCAM-1)
   but accepts statements that are "not explicitly stated but plausible".
   Self-consistency (4 sampled reasonings, P(B) averaged; pre-registered "core3 + reasonedsc")
   does not help: alone MedHallu 0.904 / CovidQA 0.893 / PubMedQA 0.892 (greedy 0.918 / 0.885 /
   0.887); in the calibrator 0.951 / 0.957 / 0.940, LODO 0.948 / 0.948 / 0.942 -- the same as
   greedy at 4x the cost (184 SU).
3. **Fine-tuning (v4)** gives the largest gains where its training data match (MedHallu,
   CovidQA), but its scores shift on PubMedQA: with the calibrator fitted elsewhere, accuracy
   drops 0.832 → 0.780 (ECE 0.19; false alarms 2%, recall 58%). Stacking all six adapters looked
   best in per-set CV (PubMedQA 0.949, Δ [+0.004, +0.023]) and is the worst under LODO (0.921 /
   0.726): **per-set CV overstated stacking.**
4. **Label budget** (`label_budget.json`, n labelled answers of the target set added to the
   other two sets, 30 repeats): core3 + v4 on PubMedQA 0.780 (n = 0) → 0.858 (25) → 0.857
   (50) → 0.861 (100) → 0.864 (200); MedHallu 0.939 → 0.957 (50); CovidQA 0.922 → 0.928 (50).
   **About 100 labelled agent answers are enough to fit the calibrator**; a trustworthy test
   needs more.
5. Label-free alternative tested and rejected: standardising each feature on the target set's
   own (unlabelled) answers repairs LODO accuracy at the benchmarks' 50% hallucination rate
   (core3 + v4 PubMedQA 0.780 → 0.858) but assumes the same rate: at 10% hallucinated answers
   false alarms rise to 0.35-0.42 (raw features: unchanged). A real agent's rate is unknown and
   probably low, so labels are needed.
6. **Did not help:** gradient-boosting calibrator; worst-claim / number-of-rejected-claims
   features; the fine-tuned claim verifiers (med64, v5full, v5cf) on top of core3 + v4 (all
   CIs include 0: the claim layer is saturated); numeric reasoning prompt v2 (rounding
   tolerance, "not given" → C; B vs C does not change the unsupported features); revision
   check (alone strong — CovidQA answers changed: hallucinated 88%, correct 8%; PubMedQA 69%
   vs 20%; MedHallu 75% vs 21% — but it overlaps with the claim verifier: +0.003 on MedHallu
   only).
7. **Error analysis, PubMedQA** (core3 + v4 at 0.5: 38 missed, 28 false alarms of 500):
   - About half of the 12 strongest false alarms are statements the abstract does not
     contain: author opinions, recommendations, speculation ("Dietitians have the expertise
     to teach chefs ...", "does not deserve further development", "replaced surgery as the
     golden standard"). Under our definition these flags are correct; HaluBench labels the
     original conclusions "Not Hallucinated". PubMedQA accuracy therefore understates
     accuracy under our definition.
   - Missed hallucinations are mostly one swapped term (VCAM-1 → ICAM-1, left → right
     ventricular, stromal → tumour compartment, multiple → single target, Bcl-2-dependent →
     independent, diagnostic → prognostic). The claim verifier rates the mostly matching
     claim as supported. In 39% of misses it did reject one claim, but the mean over claims
     diluted it, and the maximum does not help because 15% of the correct answers it passes also
     contain a rejected claim (author speculation).
   - HaluBench PubMedQA has each question once, so answers cannot be paired with the original
     conclusions; label noise cannot be estimated (one inspected miss showed no visible edit).
8. **v6 data check:** the fabricate edits gave an answer-only shortcut (answer-only TF-IDF
   probe AUC 0.967 on fabricate pairs: the hallucinated version is the one with an extra
   sentence, often "Additionally, ..."; other edits 0.53-0.68). v6b adds supported additions
   as the correct side of each fabricate pair (both sides then carry an extra sentence) and
   checks both added sentences against the abstract with the claim verifier. v6b data check:
   the length cue is gone (length AUC 0.597 -> 0.486) but the wording still differs (answer-only
   probe 0.921 on fabricate pairs): fabricated additions use "also / additionally /
   significantly / reduces risk" and round numbers, supported ones result wording ("were",
   "vs", p-values). Only a partial fix; a style-matched version would need fabricated
   additions written as result sentences plus cue balancing on the added sentence.

9. **Given v6b, the claim steps add almost nothing to detection** (`analysis/claims_value.py`,
   exploratory): v6b alone with a one-feature calibrator — LODO MedHallu 0.994 / 0.953, CovidQA
   0.977 / 0.930, PubMedQA 0.965 / 0.916; holdout CovidQA 0.978 / 0.940, PubMedQA 0.986 / 0.936 —
   vs core3 + v6b LODO 0.992 / 0.980 / 0.967, holdout 0.982 / 0.930 and 0.985 / 0.940. The
   claim steps (extraction generation, one verification pass per claim, numeric reasoning) are
   the expensive part and still give the explanation (which claim, which evidence), but on
   these benchmarks not accuracy. Benchmark answers are short and close to the evidence; on
   long multi-claim agent answers the claim steps may matter more (needs the agent's labels).

10. **Accuracy view per version** (`analysis/version_accuracy.py`, exploratory, for the Week 11
   slides; HaluBench PubMedQA test, 500 answers, half hallucinated). Judge alone, its own verdict
   (margin > 0, no calibrator): untuned 0.694, v4 0.688, v6 0.876, v6b 0.908, v7 0.648, v8 0.916;
   one-feature LODO calibrator 0.826 / 0.756 / 0.906 / 0.916 / 0.670 / 0.922; core3 + judge LODO
   (as step1_eval.json) 0.832 (core3 only) / 0.780 / 0.908 / 0.918 / 0.692 / 0.922. Answer-only
   probe accuracy at p = 0.5 on each version's new training pairs: v6 0.672, v6b 0.675, v8 0.613;
   fabricate pairs 0.815, 0.828, 0.736. By accuracy v6b did not reduce the addition shortcut
   (its probe AUC fell only 0.967 -> 0.921, see 8); v8 did.
   Untuned model, own verdict, old fine-tuning template -> its chat template (direct4): PubMedQA
   0.694 -> 0.848 (caught 0.960 -> 0.852, false alarms 0.572 -> 0.156), CovidQA 0.748 -> 0.840,
   MedHallu 0.763 -> 0.880. Fine-tuning v4's data in that chat template (v7) falls to 0.648 on
   PubMedQA: v4's data, not the template, is what fails on one-fact changes.

11. **Test vs holdout under the same settings** (`analysis/test_vs_holdout.py`, exploratory,
   2026-10-28): the holdout accuracies look higher than the test-set ones only because the holdout
   calibrator ('transfer') had PubMedQA test labels and the test-set LODO one had none. PubMedQA
   test -> holdout, judge's own verdict: v4 0.688 -> 0.665, v6 0.876 -> 0.872, v6b 0.908 -> 0.914,
   v8 0.916 -> 0.932; core3 + judge, calibrator without PubMedQA: v4 0.780 -> 0.771, v6 0.908 ->
   0.910, v6b 0.918 -> 0.936, v8 0.922 -> 0.947; calibrator with PubMedQA (test cross-fitted):
   v4 0.864 -> 0.853, v6 0.914 -> 0.921, v6b 0.920 -> 0.940, v8 0.926 -> 0.947. Every difference
   is inside its 95% interval (+-0.035 to 0.07; holdout n = 266). v4's 0.780 vs 0.853 is the
   calibrator (v4 transfers badly), not the data; v8, designed from test errors, is not lower on
   the holdout. Behaviour test as accuracy (flag rates in output/behaviour_*.json, PubMedQA test
   250 + 250): v8 0.916 with the evidence, 0.376 without it, 0.496 with another question's evidence
   (v6b 0.908 / 0.438 / 0.502; v4 0.688 / 0.492 / 0.492): no better than a coin flip without the evidence.

## Recommendation so far
- Step 1 = v6b or v8 (equal accuracy; v8 relies less on the answer text, so it is the safer
  default): best on all three medical sets under every protocol and on the untouched holdout.
  For detection alone the adapter + a calibrator is enough; keep the claim steps for
  explanations / citations.
- Without fine-tuning: direct4 (4 chat-format prompts), optionally the reasoned judge.
- Label ~100 agent answers before deploying the calibrator (calibration shifts between sources).
