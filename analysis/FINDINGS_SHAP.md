# SHAP feature analysis of the Week 9 calibrator (2026-10-13)

Script: `analysis/shap_features.py` (results `analysis/shap_results.json`,
figures `analysis/figs/shap_{bar,beeswarm,selection}_<dataset>.png`).
14 candidate features = the 11 claim-level features + `base_margin`
(untuned answer-level score) + two surface features added to check for
shortcuts (`answer_words`, `yes_no_start`; `n_claims` is also surface).
Logistic regression (LR) and gradient boosting (GB); 5-fold CV grouped by
question/document; SHAP on held-out folds only; nested selection (features
ranked on each fold's training part only).

## Results (LR, out-of-fold)
| feature set | MedHallu AUC / acc | RAGTruth AUC / acc | HaluBench AUC / acc |
|---|---|---|---|
| claims only (11) | 0.921 / 85.2% | 0.763 / 82.4% | 0.859 / 80.3% |
| claims + base (12, no surface) | 0.942 / 87.8% | 0.785 / 83.0% | 0.863 / 80.3% |
| + length, yes/no (14) | 0.947 / 88.7% | 0.805 / 83.9% | 0.863 / 80.8% |
| **core 3**: mean_lo_unsup + max_lo_unsup_reasoned + base_margin | 0.940 / 87.2% | 0.783 / 81.3% | 0.854 / 80.1% |
| answer length alone | 0.659 | 0.691 | 0.499 |
ECE stays ≈ 0.02 for every set (HaluBench core-3: 0.035).

## Findings
1. **The 11 claim features are highly redundant.** Nested selection reaches
   the full-set AUC with 1 feature on MedHallu (0.920 vs 0.921) and with 3–4
   on HaluBench. Groups with |Spearman| > 0.9: {max_lo_unsup, direct, reasoned},
   {max_lo_risk, nor_risk}.
2. **Three signals carry the model** and were in the top 5 in every fold of
   every dataset: `base_margin` (answer-level judgement; most important on
   MedHallu, mean |SHAP| 1.8), `mean_lo_unsup` (share of unsupported claims),
   `max_lo_unsup_reasoned` (most important on HaluBench, 1.09 — the numeric
   reason-then-score view). Claim-level and answer-level are complementary.
3. **Factuality features add little** (max_lo_false, risk): low SHAP except
   on RAGTruth (0.25). Consistent with Week 9 (factuality-weighted scoring
   hurt). Keep factuality as a separate output for the Confidence module,
   not as a calibrator input.
4. **Shortcut found in the calibrator: answer length.** `answer_words` is
   top-3 by SHAP on all three datasets (top-1 on RAGTruth) and alone gives
   AUC 0.66 (MedHallu) and 0.69 (RAGTruth), 0.50 on HaluBench. It adds +0.005
   / +0.020 / 0.000 AUC: a dataset-specific cue, not detection ability.
   Exclude surface features from the deployed calibrator.
5. **Importance differs across datasets** (rank agreement Spearman 0.66–0.68),
   so the calibrator must be refitted on the target domain (our agent's
   labelled answers).

## Recommendation
Deploy the **core-3 calibrator** (mean_lo_unsup, max_lo_unsup_reasoned,
base_margin), no surface features: within 0.002–0.009 AUC of the 12-feature
model, easier to explain, less to overfit. Report the factuality probability
separately.
