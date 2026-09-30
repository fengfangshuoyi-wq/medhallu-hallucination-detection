# Why v1 scored 99.4% — and the fix (2026-09-23)

## Diagnosis: answer-style shortcut, not data leakage
- No leakage: 0/1000 test questions, knowledge passages or answers appear in train.
- In MedHallu every "Not Hallucinated" answer is a human-written abstract
  conclusion; every "Hallucinated" answer is LLM-written. The label is
  predictable from the answer text alone:
  - answer length threshold: 71.7% on test
  - answer-only naive Bayes (no question, no knowledge): **91.0%**
    (`analysis/answer_only_probe.py`). Top cues: "these data", "further",
    "needed" -> Not H; "journal", "et al", "2019", "significantly enhances" -> H.
- Ablations on 400 test rows (`code/eval_ablation.py`):

| condition | base Qwen3-8B | v1 LoRA | v2 LoRA |
|---|---|---|---|
| normal | 0.715 | 0.990 | 0.988 |
| answer only (no Q/K) | 0.500 | **0.882** | 0.718 |
| knowledge from another question | 0.495 | 0.943 | 0.590 (pred H 90%) |
| real GT answer of another question (gold = H) | **1.000** | **0.635** | **1.000** |

  The base model reads the knowledge; v1 fine-tuning replaced that with a
  style classifier.

## Fix: data_v2 (`code/prepare_data_v2.py`)
- Add SWAPPED-GT negatives: the human-written ground-truth answer of the most
  similar other question (IDF token overlap), placed under this question +
  knowledge, label Hallucinated. Human style now occurs under both labels.
- Per row: GT (Not H) + one positive, 50/50 original hallucination or swapped
  GT. Classes stay 1:1.
- New tests from pqa_labeled: `test_v2.jsonl` (gt / hallucinated / swapped_gt,
  1000 each) and `test_hard.jsonl` (gt + swapped_gt only, all human-written:
  answer-only naive Bayes = 49.8%, i.e. the shortcut is gone).

## Results on test_v2 (pqa_labeled, 3000 examples)
| model | gt | hallucinated | swapped_gt | overall | hard (gt+swapped) |
|---|---|---|---|---|---|
| v1 LoRA (orig data, 16k ex, 2 ep) | 0.994 | 0.994 | 0.422 | 0.803 | 0.708 |
| v2 LoRA (data_v2, 6k ex, 1 ep) | 0.994 | 0.977 | **0.987** | 0.986 | **0.991** |

## Remaining limitation
All hallucinated answers are still LLM-written and all faithful ones human-
written, so "LLM style -> Hallucinated" is still partly learnable. Fully
removing it needs LLM-written *faithful* answers (e.g. paraphrase the GT with
an LLM and keep label Not Hallucinated). Report test_hard alongside the
original test from now on.

---

# v3 / v3b (2026-09-23, second session)

## New finding: the shortcut is content, not only authorship
Paraphrasing BOTH answer kinds with Qwen3-8B (`code/paraphrase.py`, sees the
answer only, never the knowledge) removes authorship, but an answer-only
naive Bayes still scores **78-82%** on the paraphrased pairs (`test_clean`).
MedHallu hallucinations are shorter (median 25 vs 39 words) and more
assertive/mechanistic; real conclusions hedge ("may", "suggest", "further
studies are needed"). Paraphrasing keeps content, so this cue survives.
Consequence: accuracy on the original test set can never be read as
grounding ability; report the slices below.

## Data
- `data_v3/` (`code/prepare_data_v3.py`): per row a 2x2 where authorship is
  independent of the label: gt / para_gt (Not H), swapped_gt / para_hall (H).
  4482 train rows (17.9k examples), trained on 8000, 1 epoch.
- `data_v3b/` (`code/prepare_data_v3b.py`): v3 train, adversarially filtered
  (AFLite-style, 2-fold cross-fitted answer-only probe) to the 8000 examples
  with the smallest |probe log-odds|. Probe acc on the kept set 58.5%.
  (First attempt kept the probe's confidently-WRONG examples: probe acc 9.6%,
  i.e. a 90% reverse cue -- fixed before training.)
- `test_v3.jsonl`: 999 pqa_labeled rows x 5 types (gt, para_gt,
  hallucinated, para_hall, swapped_gt).

## Slices (balanced accuracy, `analysis/slice_analysis.py`)
- clean: para_gt vs para_hall -- same author, headline number
- hard: gt vs swapped_gt -- all human-written (probe 50.3%)
- original: gt vs hallucinated -- the v1 benchmark (probe 91.0%)
- probe_wrong: examples the answer-only probe (fit on v1 train) gets wrong

Answer-only probe: clean 0.782, hard 0.503, original 0.910, all 0.727.

| model | clean acc | clean AUC | hard acc | original acc | all AUC | probe_wrong clean (n=435) | probe_wrong all (n=1563) |
|---|---|---|---|---|---|---|---|
| base | 0.689 | 0.883 | 0.753 | 0.720 | 0.925 | 0.736 | 0.782 |
| v1 | 0.931 | 0.984 | 0.709 | **0.994** | 0.967 | 0.842 | 0.704 |
| v2 | 0.928 | 0.979 | 0.990 | 0.985 | 0.992 | 0.850 | 0.911 |
| **v3** | **0.972** | 0.996 | **0.994** | 0.982 | 0.997 | **0.939** | **0.964** |
| v3b | 0.971 | **0.997** | 0.989 | 0.984 | **0.998** | 0.934 | 0.958 |

Ablations (400 rows, `code/eval_ablation.py`):

| condition | base | v1 | v2 | v3 | v3b |
|---|---|---|---|---|---|
| normal | 0.715 | 0.990 | 0.988 | 0.978 | 0.970 |
| answer only (lower = relies on context) | 0.500 | 0.882 | 0.718 | 0.752 | 0.833 |
| other question's knowledge: % predicted H (higher = reads knowledge) | 99% | 52% | 90% | **98%** | 82% |
| other question's real answer (gold H) | 1.000 | 0.635 | 1.000 | 1.000 | 1.000 |

## Reading the results
- v1 was not *only* a shortcut: 93% on clean. Its real failure is `hard`
  (70.9%): it accepts an off-question answer if it is written like a real
  conclusion.
- The base model ranks well (AUC 0.88-0.99) but is miscalibrated towards
  "Hallucinated"; accuracy understates it.
- v3 is the best model on every style-controlled slice, and the gain is
  largest exactly where surface cues mislead (probe_wrong clean 0.84 -> 0.94).
- Caveats: (1) clean uses Qwen3-8B paraphrases and v3/v3b trained on that
  paraphrase style (under both labels), v1/v2 did not. (2) swapped_gt is a
  topic mismatch, easier than a subtle fabrication; `hard` saturates.
  (3) no_context is still ~72-75% for every tuned model: the content cue in
  MedHallu cannot be removed by rewriting, only by new data (e.g. a dataset
  where faithful and hallucinated responses come from the same generator,
  such as RAGTruth). (4) single seed, 1 epoch, 8k examples.

## Recommended model
`output/qwen3-8b-lora-v3/final` (train_v3.pbs). v3b is equal on the test
slices but relies more on the answer alone in the ablations, so adversarial
filtering did not add anything on top of the 2x2 data design here.
Next steps, in order: train v3 on all 17.9k examples / 2 epochs; 2-3 seeds;
cross-dataset test on RAGTruth; calibrate the threshold on val.

---

# Round 3: seeds, full data, cross-dataset (RAGTruth), calibration

Script: `analysis/final_report.py` (table also in `analysis/final_table.json`).
New: `code/prepare_ragtruth.py`, `data_ragtruth/test_qa.jsonl` (RAGTruth QA
test, 875 responses, 160 hallucinated; all responses LLM-written, so the
MedHallu authorship cue does not exist; answer-only probe 77.6% < 81.7%
majority), `data_v3full/` (all 8068 train rows, 32,272 examples),
`train_lora.py --seed`.

| model | clean | hard | original | all AUC | calibrated all | RAGTruth bal. acc | **RAGTruth AUC** |
|---|---|---|---|---|---|---|---|
| base | 0.689 | 0.753 | 0.720 | 0.925 | 0.870 | 0.683 | 0.719 |
| v1 | 0.931 | 0.709 | **0.994** | 0.967 | 0.910 | 0.662 | 0.730 |
| v2 | 0.928 | 0.990 | 0.985 | 0.992 | 0.956 | 0.724 | **0.801** |
| v3 (3 seeds) | 0.971+-0.003 | 0.991+-0.003 | 0.983 | 0.997 | 0.979 | 0.685+-0.046 | **0.792+-0.016** |
| v3b | 0.971 | 0.989 | 0.984 | 0.998 | 0.981 | 0.673 | 0.797 |
| v3full | **0.980** | 0.994 | 0.984 | **0.999** | 0.985 | 0.622 | 0.766 |

Ablation, v3full: answer only 0.850, other question's knowledge -> 75% H
(v3: 0.752 / 98%).

## Conclusions
1. Removing the style shortcut is what transfers: RAGTruth AUC 0.73 (v1,
   same as the untuned base) -> ~0.80 (v2 / v3). v1's 99.4% bought nothing
   outside MedHallu.
2. Beyond that, MedHallu-internal gains do not transfer. v3 > v2 on the
   clean slice, but equal on RAGTruth. v3full (4x data) is best in-domain
   yet worst of the debiased models on RAGTruth (0.766, ~1.6 sd below the
   v3 seed mean) and leans more on the answer alone in the ablations: more
   MedHallu data = more of MedHallu's content cue.
3. RAGTruth accuracy depends on the threshold (seed sd 4.6 points); MedHallu-
   val calibration does not fix a domain shift. Compare transfer by AUC.
4. v3 is stable across seeds on MedHallu (sd <= 0.3 points).

## Recommendation (supersedes the one above)
- Model: `output/qwen3-8b-lora-v3/final` (or v2; indistinguishable on
  transfer). Not v1, not v3full.
- Report: the clean / hard slices AND RAGTruth AUC, never the original
  MedHallu accuracy alone.
- To go further, the data has to change, not the training: train on a mix
  of MedHallu-v3 and RAGTruth train (15k, LLM-written on both sides), and
  keep a held-out dataset for transfer. MedHallu alone has hit its ceiling.

---

# Round 4: MedHallu + RAGTruth training, held-out HaluBench (2026-09-24)

New: `code/prepare_data_v4.py` (data_v4 = 8000 MedHallu-v3 + 14,201
RAGTruth train, split by source prompt; data_v4rt = RAGTruth only),
`code/prepare_halubench.py` (held-out: DROP / FinanceBench / covidQA /
pubmedQA, 250+250 each; RAGTruth + HaluEval subsets excluded; 234 pubmedQA
rows overlapping MedHallu removed; answer-only probe 51-54% = no style cue),
`train_lora.py --max-length` (2048 for RAGTruth), `analysis/bootstrap_ci.py`.
Note: RAGTruth is in-domain for v4 / v4rt, held-out for all earlier models.

| model | MedHallu clean | hard | RAGTruth AUC | HaluBench AUC [95% CI] | DROP | FinanceB | covidQA | pubmedQA |
|---|---|---|---|---|---|---|---|---|
| base | 0.689 | 0.753 | 0.719 | 0.715 [0.694, 0.737] | 0.376 | 0.551 | 0.865 | 0.919 |
| v1 | 0.931 | 0.709 | 0.730 | 0.764 [0.743, 0.785] | 0.601 | 0.704 | 0.966 | 0.872 |
| v2 | 0.928 | 0.990 | 0.801 | **0.782** [0.761, 0.802] | 0.520 | 0.644 | 0.959 | **0.927** |
| v3 | **0.972** | **0.994** | 0.796 | 0.767 [0.746, 0.787] | 0.508 | 0.668 | 0.961 | 0.892 |
| v3full | 0.980 | 0.994 | 0.766 | 0.749 [0.728, 0.772] | 0.583 | 0.677 | 0.952 | 0.858 |
| v4rt | 0.758 | 0.840 | 0.930 (in-domain) | 0.763 [0.741, 0.783] | 0.457 | 0.641 | 0.976 | 0.876 |
| **v4** | 0.963 | **0.994** | **0.936** (in-domain) | 0.775 [0.753, 0.796] | 0.505 | 0.689 | **0.981** | 0.905 |

Paired bootstrap (B=1000), RAGTruth, vs base: v1 +0.010 (n.s.), v2 +0.080*,
v3 +0.076*. HaluBench vs v3: v2 +0.015*, v4 +0.008 (n.s.), v4rt -0.004
(n.s.), v3full -0.018*.

## Conclusions
1. Adding RAGTruth works where it is in-domain (0.80 -> 0.94 AUC) without
   hurting MedHallu (v4 clean 0.963 vs v3 0.972) -- v4 is the best all-round
   model. RAGTruth alone (v4rt) does not learn MedHallu (clean 0.758).
2. On the truly held-out HaluBench nothing moves past ~0.78 AUC: v2, v3,
   v4 are within ~0.015. The data mix changes in-domain results, not transfer.
3. The held-out ceiling is about task type: covidQA / pubmedQA (reading
   comprehension) are 0.9-0.98; DROP / FinanceBench (arithmetic, multi-hop
   numbers) are near chance for every model including the base. A
   likelihood-scored yes/no classifier cannot verify a computed number.
4. "Perfect" is not reachable with this setup; the next real gain needs a
   different method for numeric claims (let the model reason / compute
   before judging, i.e. generation with thinking, or a tool), not more
   fine-tuning data.

## Final recommendation
- All-round model: `output/qwen3-8b-lora-v4/final`.
- Report: MedHallu clean 96.3%, RAGTruth AUC 0.936 (in-domain), HaluBench
  held-out AUC 0.775 [0.753, 0.796] vs base 0.715.

---

# Style check on RAGTruth (`analysis/style_check.py`, 2026-09-29)

RAGTruth has its own shortcut: hallucination rate depends on the generator
(gpt-4 1/150, llama-2-7b 52/149). Predicting from generator identity alone
gives AUC 0.714 -- as good as the untuned base (0.719). An answer-only probe
fit on RAGTruth QA train gets 0.679.

Within-generator AUC (generator style held constant), macro over
generators with >= 5 hallucinations:

| model | overall AUC | within-generator AUC |
|---|---|---|
| base | 0.719 | 0.688 |
| v1 | 0.730 | 0.708 |
| v3 | 0.796 | 0.752 |
| v4rt | 0.930 | 0.894 |
| v4 | 0.936 | 0.907 |
| answer-only probe | 0.433 | 0.466 |

Every model loses 0.03-0.04 when style is held constant, so part of each
score is generator style; but v4 stays at 0.907 where the probe is at
chance, so most of the v4 RAGTruth gain is not style. Remaining untested
risk: cues that are neither authorship nor generator (e.g. answer length,
hedging); the decisive test is a minimal-pair set (same answer, one fact in
the knowledge edited so the label flips).
