# v5 counterfactual claims: manual check sample

30 random abstracts that passed the filters. For each: is the faithful claim supported, is the false claim clearly contradicted, and do the paraphrases keep the meaning?

## 1. edit = negation

- **Sentence:** Prostate biopsy positivity after radiotherapy (RT) is a significant determinant of eventual biochemical failure.
- **Claim:** Prostate biopsy positivity after radiotherapy (RT) is a significant determinant of eventual biochemical failure.
- **False claim:** Prostate biopsy positivity after radiotherapy (RT) is not a significant determinant of eventual biochemical failure.  (`is a significant determinant -> is not a significant determinant`)
- **Paraphrased claim (A):** The likelihood of a positive prostate biopsy following radiotherapy is a major factor in predicting future biochemical failure.
- **Paraphrased false claim (B):** Prostate biopsy positivity following radiotherapy (RT) does not significantly influence the likelihood of eventual biochemical failure.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0001, "sent_states_claim": 1.0, "sent_states_false": 0.0001}

## 2. edit = direction

- **Sentence:** Over-expression of a dominant negative MK2 inhibited HSP27 phosphorylation and significantly reduced both interleukin 1 (IL-1)beta and tumour necrosis factor (TNF)-alpha mediated release of PGE2 in HeLa cells over a 24h period.
- **Claim:** Over-expression of a dominant negative MK2 inhibited HSP27 phosphorylation and significantly reduced both IL-1beta and TNF-alpha mediated release of PGE2 in HeLa cells over 24 hours.
- **False claim:** Over-expression of a dominant negative MK2 increased HSP27 phosphorylation and significantly reduced both IL-1beta and TNF-alpha mediated release of PGE2 in HeLa cells over 24 hours.  (`inhibited -> increased`)
- **Paraphrased claim (A):** Over-expression of a dominant negative MK2 suppressed HSP27 phosphorylation and markedly decreased the release of PGE2 in HeLa cells in response to IL-1beta and TNF-alpha over a 24-hour period.
- **Paraphrased false claim (B):** Over-expression of a dominant negative MK2 led to increased phosphorylation of HSP27 and significantly decreased the release of PGE2 in HeLa cells in response to both IL-1beta and TNF-alpha over a 24-hour period.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 3. edit = strength

- **Sentence:** The skin permeability of MF was controlled by the nanoencapsulation as well as by increasing the viscosity.
- **Claim:** The skin permeability of MF was controlled by the nanoencapsulation as well as by increasing the viscosity.
- **False claim:** The skin permeability of MF was completely controlled by the nanoencapsulation as well as by increasing the viscosity.  (`controlled -> completely controlled`)
- **Paraphrased claim (A):** The permeability of MF through the skin was influenced by both nanoencapsulation and the increase in viscosity.
- **Paraphrased false claim (B):** The skin permeability of MF was entirely influenced by nanoencapsulation and by the increase in viscosity.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 4. edit = negation

- **Sentence:** RNA FISH analyses suggest that these noncoding RNAs function in mRNA metabolism as they demonstrate an intimate association of these RNA species with SC35 nuclear speckles in both human and mouse cells.
- **Claim:** RNA FISH analyses suggest that these noncoding RNAs function in mRNA metabolism as they demonstrate an intimate association of these RNA species with SC35 nuclear speckles in both human and mouse cells.
- **False claim:** RNA FISH analyses suggest that these noncoding RNAs do not function in mRNA metabolism as they demonstrate an intimate association of these RNA species with SC35 nuclear speckles in both human and mouse cells.  (`function in mRNA metabolism -> do not function in mRNA metabolism`)
- **Paraphrased claim (A):** RNA FISH analyses indicate that these noncoding RNAs are involved in mRNA metabolism, as they show a close relationship with SC35 nuclear speckles in both human and mouse cells.
- **Paraphrased false claim (B):** RNA FISH analyses indicate that these noncoding RNAs are not involved in mRNA metabolism, as they show a close association with SC35 nuclear speckles in both human and mouse cells.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 5. edit = strength

- **Sentence:** The L-FABP expression in HCC showed significant associations with preoperative levels of AFP (p=0.039), tumor size (p=0.026), histological grade (p=0.000), differential degree (p=0.000), vascular invasion (p=0.016), capsular invasion (p=0.029) and recurrence (p=0.004).
- **Claim:** L-FABP expression in HCC was significantly associated with preoperative AFP levels, tumor size, histological grade, differential degree, vascular invasion, capsular invasion, and recurrence.
- **False claim:** L-FABP expression in HCC was causally linked to preoperative AFP levels, tumor size, histological grade, differential degree, vascular invasion, capsular invasion, and recurrence.  (`significantly associated -> causally linked`)
- **Paraphrased claim (A):** L-FABP expression in hepatocellular carcinoma was significantly linked to preoperative AFP levels, tumor size, histological grade, degree of differentiation, vascular invasion, capsular invasion, and recurrence.
- **Paraphrased false claim (B):** L-FABP expression in HCC was causally associated with preoperative AFP levels, tumor size, histological grade, differential degree, vascular invasion, capsular invasion, and recurrence.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 6. edit = population

- **Sentence:** Cell surface receptor expression was studied by flow cytometry on pEC bulk cultures and differentially on IE-positive and -negative pEC.
- **Claim:** Cell surface receptor expression was studied by flow cytometry on porcine endothelial cell bulk cultures and differentially on IE-positive and -negative porcine endothelial cells.
- **False claim:** Cell surface receptor expression was studied by flow cytometry on human leukocyte bulk cultures and differentially on IE-positive and -negative porcine endothelial cells.  (`porcine endothelial cell -> human leukocyte`)
- **Paraphrased claim (A):** Cell surface receptor expression was analyzed using flow cytometry in porcine endothelial cell bulk cultures, with additional analysis performed on IE-positive and IE-negative subsets of porcine endothelial cells.
- **Paraphrased false claim (B):** Cell surface receptor expression was analyzed using flow cytometry in human leukocyte bulk cultures, as well as selectively in porcine endothelial cells that were either IE-positive or IE-negative.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.6792}

## 7. edit = negation

- **Sentence:** PAR-4 activation caused a long-lasting increase in joint blood flow and edema formation, which was not seen following injection of the control peptide.
- **Claim:** PAR-4 activation caused a long-lasting increase in joint blood flow and edema formation, which was not seen following injection of the control peptide.
- **False claim:** PAR-4 activation caused a long-lasting decrease in joint blood flow and edema formation, which was not seen following injection of the control peptide.  (`increase -> decrease`)
- **Paraphrased claim (A):** Activation of PAR-4 resulted in a prolonged increase in joint blood flow and edema, an effect that was absent after administration of the control peptide.
- **Paraphrased false claim (B):** Activation of PAR-4 resulted in a prolonged reduction in joint blood flow and a decrease in edema, an effect that was not observed after administering the control peptide.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 8. edit = number

- **Sentence:** Sobel test revealed that IGF-1 was a significant partial mediator in the relationship between age and SOS (z = -4.3).
- **Claim:** Sobel test revealed that IGF-1 was a significant partial mediator in the relationship between age and SOS (z = -4.3).
- **False claim:** Sobel test revealed that IGF-1 was a significant partial mediator in the relationship between age and SOS (z = 4.3).  (`-4.3 -> 4.3`)
- **Paraphrased claim (A):** The Sobel test indicated that IGF-1 served as a significant partial mediator in the association between age and SOS (z = -4.3).
- **Paraphrased false claim (B):** The Sobel test indicated that IGF-1 served as a significant partial mediator in the link between age and SOS (z = 4.3).
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.3775, "sent_states_claim": 1.0, "sent_states_false": 0.3775}

## 9. edit = negation

- **Sentence:** The antioxidant activities were much lower than that of the positive controls.
- **Claim:** The antioxidant activities of the extracts and fractions from S. spinosa leaves were much lower than those of the positive controls.
- **False claim:** The antioxidant activities of the extracts and fractions from S. spinosa leaves were much higher than those of the positive controls.  (`lower -> higher`)
- **Paraphrased claim (A):** The antioxidant activities of the extracts and fractions obtained from S. spinosa leaves were significantly lower compared to the positive controls.
- **Paraphrased false claim (B):** The antioxidant activities of the extracts and fractions obtained from S. spinosa leaves were significantly greater than those of the positive controls.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 10. edit = strength

- **Sentence:** Our aim was to investigate the relationship between eosinophils and NK cells in BALF in patients with different interstitial lung diseases (ILDs) focusing on eosinophilic pneumonias.
- **Claim:** The study aimed to investigate the relationship between eosinophils and NK cells in BALF among patients with various interstitial lung diseases, with a focus on eosinophilic pneumonias.
- **False claim:** The study aimed to investigate the universal relationship between eosinophils and NK cells in BALF among all patients with interstitial lung diseases, including those with eosinophilic pneumonias.  (`different -> universal`)
- **Paraphrased claim (A):** The study sought to examine the association between eosinophils and NK cells in BALF in patients with different interstitial lung diseases, particularly eosinophilic pneumonias.
- **Paraphrased false claim (B):** The study sought to examine the general connection between eosinophils and NK cells in BALF across all patients with interstitial lung diseases, encompassing those diagnosed with eosinophilic pneumonias.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0293, "sent_states_claim": 1.0, "sent_states_false": 0.5622}

## 11. edit = direction

- **Sentence:** It was found that the miss rate of polyps increased when the polyps were small (OR 4.595, p<0.001 in <5 mm/OR 3.447, p<0.001 in 5-10 mm), flat or sessile (OR 2.406, p<0.001 in flat/OR 1.768, p=0.002 in sessile), and located in the left colon (OR 1.391, p=0.007).
- **Claim:** The miss rate of polyps increased when the polyps were small, flat or sessile, and located in the left colon.
- **False claim:** The miss rate of polyps decreased when the polyps were small, flat or sessile, and located in the left colon.  (`increased -> decreased`)
- **Paraphrased claim (A):** The rate of missed polyps rose when the polyps were small, flat, or sessile and situated in the left colon.
- **Paraphrased false claim (B):** The rate of missed polyps was lower when the polyps were small, flat, or sessile and situated in the left colon.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 12. edit = direction

- **Sentence:** Intermittent pneumatic compression (IPC) has been shown, by duplex, to increase popliteal artery flow in normal legs and in legs with superficial femoral artery occlusion.
- **Claim:** Intermittent pneumatic compression (IPC) has been shown, by duplex, to increase popliteal artery flow in normal legs and in legs with superficial femoral artery occlusion.
- **False claim:** Intermittent pneumatic compression (IPC) has been shown, by duplex, to decrease popliteal artery flow in normal legs and in legs with superficial femoral artery occlusion.  (`increase -> decrease`)
- **Paraphrased claim (A):** Duplex imaging has demonstrated that intermittent pneumatic compression increases popliteal artery flow in both normal legs and those with superficial femoral artery occlusion.
- **Paraphrased false claim (B):** Intermittent pneumatic compression has been demonstrated, using duplex imaging, to reduce popliteal artery flow in both normal legs and in legs with superficial femoral artery occlusion.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 13. edit = population

- **Sentence:** Dogs with increased CPLI concentration were significantly older and had a higher serum lipase activity than dogs with a CPLI concentration within the normal reference range (P=0.001, P=0.001, respectively).
- **Claim:** Dogs with elevated CPLI concentrations were significantly older and had higher serum lipase activity than dogs with normal CPLI concentrations (P=0.001, P=0.001, respectively).
- **False claim:** Dogs with elevated CPLI concentrations were significantly younger and had lower serum lipase activity than dogs with normal CPLI concentrations (P=0.001, P=0.001, respectively).  (`older -> younger`)
- **Paraphrased claim (A):** Dogs that had increased CPLI levels were notably older and exhibited greater serum lipase activity compared to dogs with normal CPLI levels (P=0.001, P=0.001, respectively).
- **Paraphrased false claim (B):** Dogs that had higher CPLI levels were notably younger and exhibited reduced serum lipase activity compared to dogs with typical CPLI levels (P=0.001, P=0.001, respectively).
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 14. edit = negation

- **Sentence:** In the current study, we aimed to evaluate the protective effect of apelin-13, and the main mechanism.
- **Claim:** The current study aimed to evaluate the protective effect of apelin-13 and the main mechanism of its action in myocardial ischemia-reperfusion injury.
- **False claim:** The current study aimed to evaluate the harmful effect of apelin-13 and the main mechanism of its action in myocardial ischemia-reperfusion injury.  (`protective -> harmful`)
- **Paraphrased claim (A):** This study sought to assess the protective role of apelin-13 and identify the primary mechanism through which it exerts its effects in myocardial ischemia-reperfusion injury.
- **Paraphrased false claim (B):** This study sought to assess the damaging impact of apelin-13 and identify the primary mechanism through which it exerts its effects in myocardial ischemia-reperfusion injury.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 15. edit = strength

- **Sentence:** Gold nanoparticles at up to 200 μg/mL for 24 hours exerted concentration-dependent cytotoxicity and significant upregulation of mRNA expression of p53, bax, caspase-3 and caspase-9, whereas expression of anti- apoptotic bcl-2 was down-regulated.
- **Claim:** Gold nanoparticles at up to 200 μg/mL for 24 hours exerted concentration-dependent cytotoxicity and significant upregulation of mRNA expression of p53, bax, caspase-3 and caspase-9, whereas expression of anti-apoptotic bcl-2 was down-regulated in MCF-7 cells.
- **False claim:** Gold nanoparticles at up to 200 μg/mL for 24 hours exerted concentration-dependent cytotoxicity and significant upregulation of mRNA expression of p53, bax, caspase-3 and caspase-9, whereas expression of anti-apoptotic bcl-2 was down-regulated in all human cells.  (`in MCF-7 cells -> in all human cells`)
- **Paraphrased claim (A):** Exposure of MCF-7 cells to gold nanoparticles at concentrations up to 200 μg/mL for 24 hours resulted in concentration-dependent cytotoxicity and a significant increase in mRNA expression of p53, bax, caspase-3, and caspase-9, while the expression of the anti-apoptotic gene bcl-2 was decreased.
- **Paraphrased false claim (B):** Exposure to gold nanoparticles at concentrations up to 200 μg/mL for 24 hours resulted in concentration-dependent cytotoxicity and a significant increase in the mRNA expression of p53, bax, caspase-3, and caspase-9, while the expression of the anti-apoptotic gene bcl-2 was decreased in all human cell types.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 16. edit = negation

- **Sentence:** Significant increases both in PDGF and BTG were encountered in the aortic root after PTCA in patients who developed restenosis as compared to patients without restenosis.
- **Claim:** Significant increases in PDGF and BTG were observed in the aortic root after PTCA in patients who developed restenosis compared to those who did not.
- **False claim:** Significant increases in PDGF and BTG were not observed in the aortic root after PTCA in patients who developed restenosis compared to those who did not.  (`increases -> not observed`)
- **Paraphrased claim (A):** Notable rises in PDGF and BTG levels were found in the aortic root following PTCA in patients who experienced restenosis, as opposed to patients who did not.
- **Paraphrased false claim (B):** No significant increases in PDGF and BTG levels were detected in the aortic root following PTCA in patients who experienced restenosis when compared to patients who did not.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 17. edit = strength

- **Sentence:** The 5-year patency and survival rate of IVC/hepatic vein were 64.5% and 83.3%.
- **Claim:** The 5-year patency rate of IVC/hepatic vein was 64.5% and the survival rate was 83.3%.
- **False claim:** The 5-year patency and survival rate of IVC/hepatic vein were 100% and 100%.  (`64.5% and 83.3% -> 100% and 100%`)
- **Paraphrased claim (A):** The patency rate for the IVC/hepatic vein at 5 years was 64.5%, while the survival rate was 83.3%.
- **Paraphrased false claim (B):** The 5-year patency and survival rate for the IVC/hepatic vein were both 100%.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 18. edit = population

- **Sentence:** Osseotite implant discs were easier to disinfect compared with the Nanotite implant discs.
- **Claim:** Osseotite implant discs were easier to disinfect compared with Nanotite implant discs.
- **False claim:** Osseotite implant discs were easier to disinfect compared with titanium implant discs.  (`Nanotite -> titanium`)
- **Paraphrased claim (A):** Osseotite implant discs were more easily disinfected than Nanotite implant discs.
- **Paraphrased false claim (B):** Implant discs made of osseotite were more easily disinfected than those made of titanium.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.011, "sent_states_claim": 1.0, "sent_states_false": 0.0067}

## 19. edit = negation

- **Sentence:** The prophylactic amiodarone was found equally efficient in diabetics and non-diabetics, as the relative risk ratios were 1.2 (0.4-5.4) and 2.0 (0.3-12.5), respectively.
- **Claim:** Prophylactic amiodarone was found equally efficient in diabetics and non-diabetics, with relative risk ratios of 1.2 (0.4-5.4) and 2.0 (0.3-12.5), respectively.
- **False claim:** Prophylactic amiodarone was found not equally efficient in diabetics and non-diabetics, with relative risk ratios of 1.2 (0.4-5.4) and 2.0 (0.3-12.5), respectively.  (`equally efficient -> not equally efficient`)
- **Paraphrased claim (A):** Prophylactic amiodarone showed similar effectiveness in both diabetics and non-diabetics, with relative risk ratios of 1.2 (0.4-5.4) and 2.0 (0.3-12.5), respectively.
- **Paraphrased false claim (B):** Prophylactic amiodarone showed varying effectiveness between diabetics and non-diabetics, with relative risk ratios of 1.2 (0.4-5.4) and 2.0 (0.3-12.5), respectively.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 0.9999, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0953}

## 20. edit = population

- **Sentence:** The time difference was significant between adenomectomy versus UNE, UNEC, and BNE.
- **Claim:** The time difference was significant between adenomectomy versus unilateral neck exploration, unilateral neck exploration and confirmation of one contralateral parathyroid gland, and bilateral neck exploration in 33 patients with primary hyperparathyroidism.
- **False claim:** The time difference was significant between adenomectomy versus unilateral neck exploration, unilateral neck exploration and confirmation of one contralateral parathyroid gland, and bilateral neck exploration in 33 patients with type 2 diabetes.  (`primary hyperparathyroidism -> type 2 diabetes`)
- **Paraphrased claim (A):** There was a significant time difference observed among adenomectomy, unilateral neck exploration followed by confirmation of one contralateral parathyroid gland, and bilateral neck exploration in 33 patients with primary hyperparathyroidism.
- **Paraphrased false claim (B):** There was a significant time difference observed between adenomectomy, unilateral neck exploration followed by confirmation of one contralateral parathyroid gland, and bilateral neck exploration in 33 patients with type 2 diabetes.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 0.9981, "sent_states_false": 0.0474}

## 21. edit = direction

- **Sentence:** Removing relatedness between CV sets sharply decreased prediction accuracies for all traits and subpopulations, falling near zero between BGs with no known shared ancestry.
- **Claim:** Removing relatedness between CV sets sharply decreased prediction accuracies for all traits and subpopulations, causing them to fall near zero between BGs with no known shared ancestry.
- **False claim:** Removing relatedness between CV sets sharply increased prediction accuracies for all traits and subpopulations, causing them to rise near zero between BGs with no known shared ancestry.  (`decreased -> increased`)
- **Paraphrased claim (A):** Eliminating the relatedness among the CV sets significantly reduced prediction accuracies for all traits and subpopulations, resulting in accuracies approaching zero in populations with no known shared ancestry.
- **Paraphrased false claim (B):** Eliminating relatedness among the CV sets significantly improved prediction accuracies for all traits and subpopulations, leading to near-zero values between BGs that have no known shared ancestry.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 22. edit = direction

- **Sentence:** Blood flow in the LSX group was increased at 30 minutes depending on dilation of the vessel diameter compared with the control group (P < 0.05).
- **Claim:** Blood flow in the LSX group was increased at 30 minutes due to vessel dilation compared with the control group (P < 0.05).
- **False claim:** Blood flow in the LSX group was decreased at 30 minutes due to vessel dilation compared with the control group (P < 0.05).  (`increased -> decreased`)
- **Paraphrased claim (A):** At 30 minutes, the LSX group showed increased blood flow resulting from vessel dilation, which was statistically significant when compared to the control group (P < 0.05).
- **Paraphrased false claim (B):** In the LSX group, blood flow was reduced at 30 minutes as a result of vessel dilation, in contrast to the control group (P < 0.05).
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 23. edit = population

- **Sentence:** Presence of contractile reserve during low-dose dobutamine stress echo (DSE) appears predictive of cardiac resynchronization therapy (CRT) outcome.
- **Claim:** Patients with left bundle branch block (LBBB)-induced dyssynchronous motion who have contractile reserve during low-dose dobutamine stress echo (DSE) appear predictive of cardiac resynchronization therapy (CRT) outcome.
- **False claim:** Patients with left bundle branch block (LBBB)-induced dyssynchronous motion who have contractile reserve during low-dose dobutamine stress echo (DSE) appear non-predictive of cardiac resynchronization therapy (CRT) outcome.  (`predictive -> non-predictive`)
- **Paraphrased claim (A):** Patients with left bundle branch block (LBBB)-induced dyssynchronous motion who show contractile reserve during low-dose dobutamine stress echo (DSE) are predictive of a favorable response to cardiac resynchronization therapy (CRT).
- **Paraphrased false claim (B):** Patients with left bundle branch block (LBBB)-induced dyssynchronous motion who show contractile reserve during low-dose dobutamine stress echo (DSE) are not predictive of the outcome of cardiac resynchronization therapy (CRT).
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 0.9999, "sent_states_false": 0.0}

## 24. edit = direction

- **Sentence:** The patient underwent cochlear implantation and his quality of life was improved as evaluated by the Abbreviated Profile of Hearing Aid Benefit inventory.
- **Claim:** A 38-year-old male with superficial siderosis had improved quality of life after cochlear implantation as evaluated by the Abbreviated Profile of Hearing Aid Benefit inventory.
- **False claim:** A 38-year-old male with superficial siderosis had worsened quality of life after cochlear implantation as evaluated by the Abbreviated Profile of Hearing Aid Benefit inventory.  (`improved -> worsened`)
- **Paraphrased claim (A):** A 38-year-old male with superficial siderosis experienced an improvement in quality of life following cochlear implantation, as measured by the Abbreviated Profile of Hearing Aid Benefit inventory.
- **Paraphrased false claim (B):** A 38-year-old male with superficial siderosis experienced a decline in quality of life following cochlear implantation, as measured by the Abbreviated Profile of Hearing Aid Benefit inventory.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 0.9959, "sent_states_false": 0.0}

## 25. edit = direction

- **Sentence:** DI was higher and did not change after BPD-DS in NG.
- **Claim:** In normoglycemic subjects, the disposition index was higher and did not change after BPD-DS.
- **False claim:** In normoglycemic subjects, the disposition index was lower and did change after BPD-DS.  (`higher -> lower`)
- **Paraphrased claim (A):** In individuals with normal blood sugar levels, the disposition index was elevated and remained unchanged following BPD-DS.
- **Paraphrased false claim (B):** In individuals with normal blood sugar levels, the disposition index was lower and remained unchanged following BPD-DS.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 0.5622, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 26. edit = population

- **Sentence:** Median bleeding before study drug administration was not different between aprotinin (200 mL) and placebo (212.5 mL) groups.
- **Claim:** Median bleeding before study drug administration was not different between aprotinin and placebo groups (200 mL vs 212.5 mL).
- **False claim:** Median bleeding before study drug administration was not different between aprotinin and pediatric placebo groups (200 mL vs 212.5 mL).  (`patients undergoing cardiac surgery with CPB -> patients undergoing cardiac surgery with CPB and pediatric patients`)
- **Paraphrased claim (A):** The median amount of bleeding prior to administering the study drug was similar in the aprotinin group and the placebo group (200 mL versus 212.5 mL).
- **Paraphrased false claim (B):** The median amount of bleeding prior to administering the study drug was similar between the aprotinin group and the pediatric placebo group (200 mL versus 212.5 mL).
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.1824}

## 27. edit = strength

- **Sentence:** VPA significantly attenuated the alterations induced by COC treatment, but did not affect the corticosterone level.
- **Claim:** VPA significantly attenuated the alterations induced by COC treatment, but did not affect the corticosterone level in female Wistar rats.
- **False claim:** VPA completely attenuated the alterations induced by COC treatment, but did not affect the corticosterone level in female Wistar rats.  (`significantly -> completely`)
- **Paraphrased claim (A):** VPA significantly reduced the changes caused by COC treatment, but had no effect on the corticosterone level in female Wistar rats.
- **Paraphrased false claim (B):** VPA fully reversed the changes caused by COC treatment, yet it did not influence the corticosterone levels in female Wistar rats.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 0.9999, "claim_states_false": 0.0, "sent_states_claim": 0.9707, "sent_states_false": 0.0}

## 28. edit = population

- **Sentence:** There was no evidence that these pregnancy disorders were associated with coronary heart disease in the offspring.
- **Claim:** There was no evidence that pre-eclampsia or gestational hypertension were associated with coronary heart disease in the offspring.
- **False claim:** There was no evidence that pre-eclampsia or gestational hypertension were associated with coronary heart disease in the mothers.  (`offspring -> mothers`)
- **Paraphrased claim (A):** No evidence was found linking pre-eclampsia or gestational hypertension to coronary heart disease in the offspring.
- **Paraphrased false claim (B):** No evidence was found linking pre-eclampsia or gestational hypertension to coronary heart disease in the mothers.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 0.9999, "sent_states_false": 0.0}

## 29. edit = negation

- **Sentence:** Some studies have reported that flavonoids derived from Erythrina plants can provide such beneficial effects on memory.
- **Claim:** Some studies have reported that flavonoids derived from Erythrina plants can provide beneficial effects on memory.
- **False claim:** Some studies have reported that flavonoids derived from Erythrina plants cannot provide beneficial effects on memory.  (`can provide -> cannot provide`)
- **Paraphrased claim (A):** Certain studies have indicated that flavonoids obtained from Erythrina plants may offer positive impacts on memory.
- **Paraphrased false claim (B):** Some studies have indicated that flavonoids obtained from Erythrina plants do not offer beneficial effects on memory.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 30. edit = negation

- **Sentence:** The effect of TMR on memory for the picture locations (direct cue-memory associations) and picture-word pairs (indirect cue-memory associations) was then examined.
- **Claim:** The effect of TMR on memory for the picture locations and picture-word pairs was then examined.
- **False claim:** The effect of TMR on memory for the picture locations and picture-word pairs was not then examined.  (`was then examined -> was not then examined`)
- **Paraphrased claim (A):** The impact of TMR on memory for the locations of the pictures and the picture-word pairs was subsequently analyzed.
- **Paraphrased false claim (B):** The impact of TMR on memory regarding picture locations and picture-word pairs was not investigated subsequently.
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0004}
