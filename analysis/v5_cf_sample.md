# v5 counterfactual claims: manual check sample

30 random abstracts that passed the filters. For each: is the faithful claim supported, is the false claim clearly contradicted, and do the paraphrases keep the meaning?

## 1. edit = negation

- **Sentence:** However, silencing IGF-1R significantly sensitizes ovarian cancer cells to Niclosamide-induced anti-proliferative and anticancer activities both in vitro and in vivo.
- **Claim:** Silencing IGF-1R significantly sensitizes ovarian cancer cells to Niclosamide-induced anti-proliferative and anticancer activities both in vitro and in vivo.
- **False claim:** Silencing IGF-1R does not significantly sensitize ovarian cancer cells to Niclosamide-induced anti-proliferative and anticancer activities both in vitro and in vivo.  (`significantly sensitizes -> does not significantly sensitize`)
- **Paraphrased claim (A):** Reducing the activity of IGF-1R greatly enhances the effectiveness of Niclosamide in preventing the growth and cancer progression of ovarian cancer cells, both in laboratory settings and in living organisms.
- **Paraphrased false claim (B):** The suppression of IGF-1R does not markedly enhance the anti-proliferative and anticancer effects of Niclosamide in ovarian cancer cells, whether in laboratory settings or in living organisms.
- **C (not mentioned):** paraphrased false claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 2. edit = number

- **Sentence:** DHEAS/FT of the control group was higher than that of PCOS group (684.93 ± 300.54 to 517.2 ± 300.8, p < 0.001).
- **Claim:** The DHEAS/FT ratio in the control group was higher than in the PCOS group (684.93 ± 300.54 vs 517.2 ± 300.8, p < 0.001).
- **False claim:** The DHEAS/FT ratio in the control group was higher than in the PCOS group (684.93 ± 300.54 vs 1517.2 ± 300.8, p < 0.001).  (`517.2 -> 1517.2`)
- **Paraphrased claim (A):** In the control group, the DHEAS/FT ratio was greater compared to the PCOS group (684.93 ± 300.54 versus 517.2 ± 300.8, p < 0.001).
- **Paraphrased false claim (B):** In the control group, the DHEAS/FT ratio was greater compared to the PCOS group (684.93 ± 300.54 vs 1517.2 ± 300.8, p < 0.001).
- **C (not mentioned):** paraphrased false claim with related
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 3. edit = population

- **Sentence:** Our results reveal a significant upregulation of acid sphingomyelinase in the serum of patients with chronic liver disease as compared to healthy individuals (p<0.001).
- **Claim:** Our results reveal a significant upregulation of acid sphingomyelinase in the serum of patients with chronic liver disease compared to healthy volunteers (p<0.001).
- **False claim:** Our results reveal a significant upregulation of acid sphingomyelinase in the serum of patients with chronic liver disease compared to patients with chronic hepatitis C virus infection (p<0.001).  (`healthy individuals -> patients with chronic hepatitis C virus infection`)
- **Paraphrased claim (A):** The study shows a statistically significant increase in acid sphingomyelinase levels in the serum of patients with chronic liver disease when compared to healthy individuals (p<0.001).
- **Paraphrased false claim (B):** The study shows a significant increase in acid sphingomyelinase levels in the serum of patients with chronic liver disease when compared to those with chronic hepatitis C virus infection (p<0.001).
- **C (not mentioned):** paraphrased false claim with related
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 4. edit = number

- **Sentence:** FD+ did not demonstrate an association with primary fascial closure [Odds ratio (OR) 1.5, 95% confidence interval (CI) 0.260-8.307; P=0.663].
- **Claim:** FD+ patients did not show an association with primary fascial closure, with an odds ratio of 1.5 (95% CI 0.260-8.307) and P=0.663.
- **False claim:** FD+ patients did not show an association with primary fascial closure, with an odds ratio of 1.5 (95% CI 0.260-8.307) and P=0.001.  (`0.663 -> 0.001`)
- **Paraphrased claim (A):** Patients with FD+ did not demonstrate an association with primary fascial closure, as indicated by an odds ratio of 1.5 (95% CI 0.260-8.307) and a P-value of 0.663.
- **Paraphrased false claim (B):** Patients with FD+ did not demonstrate an association with primary fascial closure, with an odds ratio of 1.5 (95% CI 0.260-8.307) and P=0.001.
- **C (not mentioned):** paraphrased claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 5. edit = direction

- **Sentence:** HIV infection, watching television >or=3 hours/day, and being from the Chicago, IL, area were associated with a lower-quality diet.
- **Claim:** HIV-infected youth, those who watch television more than 3 hours per day, and those from the Chicago, IL area had a lower-quality diet.
- **False claim:** HIV-infected youth, those who watch television more than 3 hours per day, and those from the Chicago, IL area had a higher-quality diet.  (`lower-quality -> higher-quality`)
- **Paraphrased claim (A):** HIV-infected youth, individuals who spend more than 3 hours daily watching television, and people from the Chicago, IL area were found to have a lower-quality diet.
- **Paraphrased false claim (B):** HIV-infected youth, individuals who spend more than 3 hours daily watching television, and people from the Chicago, IL area were found to have a higher-quality diet.
- **C (not mentioned):** paraphrased claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 6. edit = negation

- **Sentence:** Under grape must conditions, the inheritance of mitochondrial DNA poorly impacted the fermentative performance of interspecific hybrids, unlike the hybrids with S. cerevisiae mitochondrial inheritance, which displayed increased tolerance to oxidative stress and dehydration, and showed an extended chronological longevity when cells were grown with aeration.
- **Claim:** Under grape must conditions, the inheritance of mitochondrial DNA had little impact on the fermentative performance of interspecific hybrids, unlike the hybrids with S. cerevisiae mitochondrial inheritance, which showed increased tolerance to oxidative stress and dehydration and extended chronological longevity when grown with aeration.
- **False claim:** Under grape must conditions, the inheritance of mitochondrial DNA had a significant impact on the fermentative performance of interspecific hybrids, unlike the hybrids with S. cerevisiae mitochondrial inheritance, which showed increased tolerance to oxidative stress and dehydration and extended chronological longevity when grown with aeration.  (`poorly impacted -> had a significant impact`)
- **Paraphrased claim (A):** Under grape must conditions, the inheritance of mitochondrial DNA had minimal effect on the fermentative performance of interspecific hybrids, in contrast to hybrids with S. cerevisiae mitochondrial inheritance, which exhibited greater tolerance to oxidative stress and dehydration and longer chronological longevity when grown under aeration.
- **Paraphrased false claim (B):** Under grape must conditions, the inheritance of mitochondrial DNA significantly affected the fermentative performance of interspecific hybrids, whereas hybrids with S. cerevisiae mitochondrial inheritance exhibited greater tolerance to oxidative stress and dehydration, along with extended chronological longevity when grown under aeration.
- **C (not mentioned):** paraphrased false claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0012}

## 7. edit = direction

- **Sentence:** Male patients with PKDL had significantly higher levels of testosterone, which regressed significantly with miltefosine, not with sodium antimony gluconate.
- **Claim:** Male PKDL patients had significantly higher testosterone levels that regressed with miltefosine rather than sodium antimony gluconate.
- **False claim:** Male PKDL patients had significantly lower testosterone levels that regressed with miltefosine rather than sodium antimony gluconate.  (`higher -> lower`)
- **Paraphrased claim (A):** Male patients with post-kala-azar dermal leishmaniasis had significantly elevated testosterone levels, which decreased with miltefosine treatment compared to sodium antimony gluconate.
- **Paraphrased false claim (B):** Male patients with post-kala-azar dermal leishmaniasis had significantly reduced testosterone levels, which decreased with miltefosine treatment compared to sodium antimony gluconate.
- **C (not mentioned):** paraphrased false claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 0.9991, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 8. edit = direction

- **Sentence:** AP ameliorated BLM-induced PAH in rats with reductions of FGF-2, VEGF, von Willebrand factor (vWF) and VASH-2 expression, whereas an increase of VASH-1 expression.
- **Claim:** AP ameliorated BLM-induced PAH in rats with reductions of FGF-2, VEGF, von Willebrand factor (vWF) and VASH-2 expression, and an increase of VASH-1 expression.
- **False claim:** AP worsened BLM-induced PAH in rats with reductions of FGF-2, VEGF, von Willebrand factor (vWF) and VASH-2 expression, and an increase of VASH-1 expression.  (`ameliorated -> worsened`)
- **Paraphrased claim (A):** AP improved BLM-induced PAH in rats by reducing the expression of FGF-2, VEGF, von Willebrand factor (vWF), and VASH-2, while increasing the expression of VASH-1.
- **Paraphrased false claim (B):** AP exacerbated BLM-induced PAH in rats, characterized by decreased levels of FGF-2, VEGF, von Willebrand factor (vWF), and VASH-2, along with increased expression of VASH-1.
- **C (not mentioned):** paraphrased false claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 9. edit = number

- **Sentence:** Patients with perfusion defects >10% had significantly longer lysis time (p<0.05), and higher levels of plasminogen activator inhibitor-1 (p<0.01) than those with perfusion defects <10%.
- **Claim:** Patients with perfusion defects >10% had significantly longer lysis time (p<0.05) and higher levels of plasminogen activator inhibitor-1 (p<0.01) than those with perfusion defects <10%.
- **False claim:** Patients with perfusion defects >10% had significantly shorter lysis time (p<0.05) and higher levels of plasminogen activator inhibitor-1 (p<0.01) than those with perfusion defects <10%.  (`longer -> shorter`)
- **Paraphrased claim (A):** Patients who had perfusion defects greater than 10% experienced significantly longer lysis time (p<0.05) and elevated levels of plasminogen activator inhibitor-1 (p<0.01) compared to patients with perfusion defects less than 10%.
- **Paraphrased false claim (B):** Patients who had perfusion defects greater than 10% showed a significantly shorter lysis time (p<0.05) and higher levels of plasminogen activator inhibitor-1 (p<0.01) compared to patients with perfusion defects less than 10%.
- **C (not mentioned):** paraphrased false claim with related
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 10. edit = population

- **Sentence:** We treated the cell lines BON, QGP1, KRJ-I and LCC-18 with increasing concentrations of the inhibitor PKI-587, and compared with everolimus and DMSO.
- **Claim:** The cell lines BON, QGP1, KRJ-I and LCC-18 were treated with increasing concentrations of PKI-587 and compared with everolimus and DMSO.
- **False claim:** The cell lines BON, QGP1, KRJ-I and LCC-18 were treated with increasing concentrations of PKI-587 and compared with everolimus and pediatric patients.  (`DMSO -> pediatric patients`)
- **Paraphrased claim (A):** The cell lines BON, QGP1, KRJ-I, and LCC-18 were exposed to escalating doses of PKI-587 and were evaluated alongside everolimus and DMSO.
- **Paraphrased false claim (B):** The cell lines BON, QGP1, KRJ-I, and LCC-18 were exposed to escalating doses of PKI-587 and were evaluated alongside everolimus and data from pediatric patients.
- **C (not mentioned):** paraphrased false claim with related
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 11. edit = negation

- **Sentence:** The AF duration did not differ between the two groups.
- **Claim:** The AF duration was the same between the ibutilide-treated group and the control group.
- **False claim:** The AF duration was different between the ibutilide-treated group and the control group.  (`did not differ -> differed`)
- **Paraphrased claim (A):** The AF duration did not differ between the ibutilide-treated group and the control group.
- **Paraphrased false claim (B):** The duration of atrial fibrillation varied between the group treated with ibutilide and the control group.
- **C (not mentioned):** paraphrased false claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 12. edit = negation

- **Sentence:** Fenhexamid, an effective antibotrytis fungicide, has not been registered in China, but our preliminary study detected fenhexamid-resistant (HydR) isolates from strawberry in Zhejiang Province.
- **Claim:** Fenhexamid, an effective antibotrytis fungicide, has not been registered in China, but our preliminary study detected fenhexamid-resistant (HydR) isolates from strawberry in Zhejiang Province.
- **False claim:** Fenhexamid, an effective antibotrytis fungicide, has been registered in China, but our preliminary study detected fenhexamid-resistant (HydR) isolates from strawberry in Zhejiang Province.  (`has not been registered -> has been registered`)
- **Paraphrased claim (A):** Fenhexamid, which is effective against botrytis, has not been approved for use in China, yet our initial research identified fenhexamid-resistant (HydR) strains of the fungus from strawberries in Zhejiang Province.
- **Paraphrased false claim (B):** Fenhexamid, a fungicide effective against botrytis, is registered in China, yet our initial research identified fenhexamid-resistant (HydR) strains of the fungus from strawberry samples in Zhejiang Province.
- **C (not mentioned):** paraphrased claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 13. edit = population

- **Sentence:** Lithium significantly inhibited LPS-induced astrocytes activation and pro-inflammatory cytokine production, as well as LPS-induced TLR4 expression.
- **Claim:** Lithium significantly inhibited LPS-induced astrocytes activation and pro-inflammatory cytokine production, as well as LPS-induced TLR4 expression in primary astrocytes.
- **False claim:** Lithium significantly inhibited LPS-induced astrocytes activation and pro-inflammatory cytokine production, as well as LPS-induced TLR4 expression in neurons.  (`primary astrocytes -> neurons`)
- **Paraphrased claim (A):** Lithium markedly suppressed LPS-induced astrocyte activation and the production of pro-inflammatory cytokines, along with LPS-induced TLR4 expression in primary astrocytes.
- **Paraphrased false claim (B):** Lithium markedly suppressed LPS-induced astrocyte activation and the production of pro-inflammatory cytokines, as well as LPS-induced TLR4 expression in neurons.
- **C (not mentioned):** paraphrased false claim with related
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 14. edit = direction

- **Sentence:** Subarachnoid haemorrhage reduced neurological scores and increased brain oedema and blood-brain barrier permeability.
- **Claim:** Subarachnoid haemorrhage in adult rats reduced neurological scores and increased brain oedema and blood-brain barrier permeability.
- **False claim:** Subarachnoid haemorrhage in adult rats increased neurological scores and decreased brain oedema and blood-brain barrier permeability.  (`reduced -> increased; increased -> decreased`)
- **Paraphrased claim (A):** In adult rats, subarachnoid haemorrhage led to lower neurological scores and higher levels of brain oedema along with increased blood-brain barrier permeability.
- **Paraphrased false claim (B):** In adult rats, subarachnoid haemorrhage led to higher neurological scores and reduced brain swelling along with lower blood-brain barrier permeability.
- **C (not mentioned):** paraphrased claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 15. edit = population

- **Sentence:** Cytochemical fluorescence studies, which included monoclonal antibodies against polymerized tubulin, were applied to elucidate effects on mitosis and microtubule assembly in maize roots.
- **Claim:** Cytochemical fluorescence studies using monoclonal antibodies against polymerized tubulin were used to examine effects on mitosis and microtubule assembly in maize roots.
- **False claim:** Cytochemical fluorescence studies using monoclonal antibodies against polymerized tubulin were used to examine effects on mitosis and microtubule assembly in soybean roots.  (`maize -> soybean`)
- **Paraphrased claim (A):** Cytochemical fluorescence techniques involving monoclonal antibodies directed against polymerized tubulin were employed to investigate their impact on mitosis and microtubule assembly in maize root cells.
- **Paraphrased false claim (B):** Researchers conducted cytochemical fluorescence analyses with monoclonal antibodies targeting polymerized tubulin to investigate their impact on mitosis and microtubule formation in soybean root cells.
- **C (not mentioned):** paraphrased claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 16. edit = number

- **Sentence:** A significant correlation (r(2) = 0.36) was found between high SGCs and impaired renal function assessed by raised plasma creatinine levels regardless of treatment options.
- **Claim:** A significant correlation (r² = 0.36) was found between high SGCs and impaired renal function assessed by raised plasma creatinine levels regardless of treatment options.
- **False claim:** A significant correlation (r² = 0.85) was found between high SGCs and impaired renal function assessed by raised plasma creatinine levels regardless of treatment options.  (`0.36 -> 0.85`)
- **Paraphrased claim (A):** A significant correlation (r² = 0.36) was observed between high SGCs and impaired renal function, as indicated by elevated plasma creatinine levels, irrespective of the treatment approach.
- **Paraphrased false claim (B):** A strong correlation (r² = 0.85) was observed between high SGCs and reduced kidney function, as indicated by elevated plasma creatinine levels, irrespective of the treatment approach.
- **C (not mentioned):** paraphrased false claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 17. edit = number

- **Sentence:** Asfotase alfa was associated with improved survival in treated patients vs historical controls: 95% vs 42% at age 1 year and 84% vs 27% at age 5 years, respectively (P < .0001, Kaplan-Meier log-rank test).
- **Claim:** Asfotase alfa was associated with improved survival in treated patients compared to historical controls: 95% vs 42% at age 1 year and 84% vs 27% at age 5 years, respectively (P < .0001, Kaplan-Meier log-rank test).
- **False claim:** Asfotase alfa was associated with improved survival in treated patients compared to historical controls: 95% vs 42% at age 1 year and 84% vs 27% at age 5 years, respectively (P > .05, Kaplan-Meier log-rank test).  (`P < .0001 -> P > .05`)
- **Paraphrased claim (A):** Asfotase alfa was linked to better survival rates in treated patients when compared to historical controls: 95% versus 42% at age 1 year and 84% versus 27% at age 5 years, respectively (P < .0001, Kaplan-Meier log-rank test).
- **Paraphrased false claim (B):** Asfotase alfa was linked to better survival rates in treated patients when compared to historical controls: 95% versus 42% at one year of age and 84% versus 27% at five years of age, respectively (P > .05, Kaplan-Meier log-rank test).
- **C (not mentioned):** paraphrased false claim with related
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0001}

## 18. edit = strength

- **Sentence:** ADMA was associated with viral load, sCD14, D-dimer, and low CD4 T-cell count in untreated HIV infection.
- **Claim:** ADMA was associated with viral load, sCD14, D-dimer, and low CD4 T-cell count in untreated HIV infection.
- **False claim:** ADMA causes viral load, sCD14, D-dimer, and low CD4 T-cell count in untreated HIV infection.  (`associated -> causes`)
- **Paraphrased claim (A):** In untreated HIV infection, ADMA showed an association with viral load, sCD14, D-dimer, and a low CD4 T-cell count.
- **Paraphrased false claim (B):** In untreated HIV infection, ADMA is associated with increased viral load, sCD14 levels, D-dimer concentrations, and reduced CD4 T-cell counts.
- **C (not mentioned):** paraphrased false claim with related
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 0.9988, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 19. edit = negation

- **Sentence:** However, it is not clear whether these alterations are associated with changes of iron metabolism in body fluids.
- **Claim:** It is unclear if the increased iron deposition in the basal ganglia of MS patients is associated with changes in iron metabolism in body fluids.
- **False claim:** It is clear if the increased iron deposition in the basal ganglia of MS patients is associated with changes in iron metabolism in body fluids.  (`unclear -> clear`)
- **Paraphrased claim (A):** It is unclear whether the increased iron deposition in the basal ganglia of MS patients is linked to alterations in iron metabolism within body fluids.
- **Paraphrased false claim (B):** It is clear whether the increased iron deposition in the basal ganglia of MS patients is linked to changes in iron metabolism in body fluids.
- **C (not mentioned):** paraphrased false claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 0.9988, "para_false_back": 0.9993, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 20. edit = direction

- **Sentence:** Islet grafts contaminated with exocrine tissue showed a significantly (P<0.05) lower take rate initially after transplantation when compared with purified islet grafts.
- **Claim:** Islet grafts contaminated with exocrine tissue had a significantly lower take rate initially after transplantation compared to purified islet grafts.
- **False claim:** Islet grafts contaminated with exocrine tissue had a significantly higher take rate initially after transplantation compared to purified islet grafts.  (`lower -> higher`)
- **Paraphrased claim (A):** Islet grafts that included contaminated exocrine tissue showed a significantly reduced initial take rate following transplantation compared to grafts that were purified.
- **Paraphrased false claim (B):** Islet grafts that included contaminated exocrine tissue showed a significantly greater initial take rate following transplantation compared to grafts that were purified.
- **C (not mentioned):** paraphrased claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 21. edit = negation

- **Sentence:** The expression of the transcription factors distal-less homeobox 3 (DLX3), alkaline phosphatase (ALP) and bone morphogenetic protein 2 (BMP2), which are all regulators and markers of the osteogenic differentiation in dental stem cells, was determined by quantitative reverse transcription-polymerase chain reaction (qRT-PCR).
- **Claim:** The expression of DLX3, ALP, and BMP2 in dental stem cells was determined by qRT-PCR.
- **False claim:** The expression of DLX3, ALP, and BMP2 in dental stem cells was not determined by qRT-PCR.  (`was determined -> was not determined`)
- **Paraphrased claim (A):** The levels of DLX3, ALP, and BMP2 in dental stem cells were measured using qRT-PCR.
- **Paraphrased false claim (B):** The levels of DLX3, ALP, and BMP2 expression in dental stem cells were not assessed using qRT-PCR.
- **C (not mentioned):** paraphrased claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 22. edit = direction

- **Sentence:** Excluding endoscopy costs, cost of medical evaluation was fivefold higher for children evaluated by a gastroenterologist, with higher cost across blood work, stool studies, breath testing, and diagnostic imaging.
- **Claim:** Excluding endoscopy costs, medical evaluation cost was fivefold higher for children seen by a gastroenterologist compared to those seen by a pediatrician, with higher costs across blood work, stool studies, breath testing, and diagnostic imaging.
- **False claim:** Excluding endoscopy costs, medical evaluation cost was fivefold lower for children seen by a gastroenterologist compared to those seen by a pediatrician, with higher costs across blood work, stool studies, breath testing, and diagnostic imaging.  (`higher -> lower`)
- **Paraphrased claim (A):** When excluding endoscopy expenses, the cost of medical evaluation was five times greater for children who saw a gastroenterologist compared to those who saw a pediatrician, with elevated costs observed in blood tests, stool analyses, breath tests, and diagnostic imaging.
- **Paraphrased false claim (B):** When excluding the cost of endoscopy, the medical evaluation cost for children treated by a gastroenterologist was five times lower than for those treated by a pediatrician, with higher costs observed in blood work, stool studies, breath testing, and diagnostic imaging.
- **C (not mentioned):** paraphrased claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 23. edit = number

- **Sentence:** Increased home use of syrup of ipecac, decreased frequency of ingestion of "high-risk" drugs, and increased staff experience were associated with decreased referral to a health care facility (P < .0001 for each variable).
- **Claim:** Increased home use of syrup of ipecac, decreased frequency of ingestion of 'high-risk' drugs, and increased staff experience were associated with decreased referral to a health care facility (P < .0001 for each variable).
- **False claim:** Increased home use of syrup of ipecac, decreased frequency of ingestion of 'high-risk' drugs, and increased staff experience were associated with increased referral to a health care facility (P < .0001 for each variable).  (`decreased -> increased`)
- **Paraphrased claim (A):** Higher use of syrup of ipecac at home, lower frequency of ingestion of 'high-risk' drugs, and greater staff experience were linked to a reduced need for referral to a health care facility (P < .0001 for each variable).
- **Paraphrased false claim (B):** Higher use of syrup of ipecac at home, lower frequency of ingestion of 'high-risk' drugs, and greater staff experience were linked to a higher rate of referral to a health care facility (P < .0001 for each variable).
- **C (not mentioned):** paraphrased claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 24. edit = negation

- **Sentence:** There were no differences in patient demographics, antral follicle count, cycle stimulation characteristics, fertilization rates, embryo quantity or quality, embryo cryopreservation rates, clinical pregnancy rates, live birth rates, or ovarian hyperstimulation syndrome between the groups.
- **Claim:** There were no differences in patient demographics, antral follicle count, cycle stimulation characteristics, fertilization rates, embryo quantity or quality, embryo cryopreservation rates, clinical pregnancy rates, live birth rates, or ovarian hyperstimulation syndrome between the groups.
- **False claim:** There were differences in patient demographics, antral follicle count, cycle stimulation characteristics, fertilization rates, embryo quantity or quality, embryo cryopreservation rates, clinical pregnancy rates, live birth rates, or ovarian hyperstimulation syndrome between the groups.  (`no differences -> differences`)
- **Paraphrased claim (A):** No differences were observed between the groups in terms of patient demographics, antral follicle count, cycle stimulation characteristics, fertilization rates, number and quality of embryos, embryo cryopreservation rates, clinical pregnancy rates, live birth rates, or occurrence of ovarian hyperstimulation syndrome.
- **Paraphrased false claim (B):** Differences were observed among the groups in terms of patient demographics, antral follicle count, cycle stimulation features, fertilization rates, number or quality of embryos, embryo cryopreservation rates, clinical pregnancy rates, live birth rates, and occurrence of ovarian hyperstimulation syndrome.
- **C (not mentioned):** paraphrased false claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 25. edit = population

- **Sentence:** Cotransfection with IkappaBalphaS/A increased IL-1-inducible SOCS-3 promoter activity, but not SOCS-3 mRNA or protein.
- **Claim:** CWSV-1 cells cotransfected with IkappaBalphaS/A showed increased IL-1-inducible SOCS-3 promoter activity but no change in SOCS-3 mRNA or protein levels.
- **False claim:** CWSV-1 cells cotransfected with IkappaBalphaS/A showed increased IL-1-inducible SOCS-3 promoter activity but no change in SOCS-3 mRNA or protein levels in human liver cells.  (`CWSV-1 cells -> human liver cells`)
- **Paraphrased claim (A):** CWSV-1 cells that were cotransfected with IkappaBalphaS/A exhibited enhanced IL-1-inducible SOCS-3 promoter activity, yet there was no alteration in SOCS-3 mRNA or protein levels.
- **Paraphrased false claim (B):** Human liver cells cotransfected with CWSV-1 cells and IkappaBalphaS/A exhibited enhanced IL-1-inducible SOCS-3 promoter activity, but there was no alteration in SOCS-3 mRNA or protein levels.
- **C (not mentioned):** paraphrased claim with related
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0007}

## 26. edit = population

- **Sentence:** Analysis of salivary electrolytes and total protein showed that mean levels of sodium, potassium and bicarbonate increased with age significantly while mean levels of calcium, chloride, phosphate and total protein did not show significant change among the groups.
- **Claim:** Analysis of salivary electrolytes and total protein showed that mean levels of sodium, potassium and bicarbonate increased with age significantly while mean levels of calcium, chloride, phosphate and total protein did not show significant change among the groups.
- **False claim:** Analysis of salivary electrolytes and total protein showed that mean levels of sodium, potassium and bicarbonate increased with age significantly while mean levels of calcium, chloride, phosphate and total protein did not show significant change among the female rats.  (`male Wistar rats -> female rats`)
- **Paraphrased claim (A):** The analysis of salivary electrolytes and total protein revealed that the mean levels of sodium, potassium, and bicarbonate significantly increased with age, whereas the mean levels of calcium, chloride, phosphate, and total protein remained unchanged across the different groups.
- **Paraphrased false claim (B):** Analysis of salivary electrolytes and total protein revealed that the mean levels of sodium, potassium, and bicarbonate significantly increased with age, whereas the mean levels of calcium, chloride, phosphate, and total protein remained unchanged in female rats.
- **C (not mentioned):** paraphrased claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 27. edit = direction

- **Sentence:** Significantly higher numbers of phospho-H2AX foci were observed in GEM pre-treated cells than in untreated cells after irradiation.
- **Claim:** GEM pre-treated pancreatic cancer cells showed significantly higher phospho-H2AX foci numbers than untreated cells after irradiation.
- **False claim:** GEM pre-treated pancreatic cancer cells showed significantly lower phospho-H2AX foci numbers than untreated cells after irradiation.  (`higher -> lower`)
- **Paraphrased claim (A):** Pancreatic cancer cells that were pre-treated with GEM exhibited a significantly greater number of phospho-H2AX foci compared to untreated cells following irradiation.
- **Paraphrased false claim (B):** Pancreatic cancer cells that were pre-treated with GEM exhibited a significantly reduced number of phospho-H2AX foci compared to untreated cells following irradiation.
- **C (not mentioned):** paraphrased false claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 28. edit = population

- **Sentence:** The peripapillary retinoschisis did not show a topographic association with the underlying chronic CSC- or PCV-associated lesions.
- **Claim:** The peripapillary retinoschisis in patients with pachychoroid spectrum diseases did not show a topographic association with the underlying chronic CSC- or PCV-associated lesions.
- **False claim:** The peripapillary retinoschisis in patients with glaucoma did not show a topographic association with the underlying chronic CSC- or PCV-associated lesions.  (`pachychoroid spectrum diseases -> glaucoma`)
- **Paraphrased claim (A):** In patients with pachychoroid spectrum diseases, peripapillary retinoschisis did not demonstrate a topographic relationship with the underlying chronic CSC- or PCV-related lesions.
- **Paraphrased false claim (B):** In patients with glaucoma, peripapillary retinoschisis did not demonstrate a topographic link to the underlying chronic CSC- or PCV-related lesions.
- **C (not mentioned):** paraphrased claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 0.9914, "sent_states_false": 0.0001}

## 29. edit = negation

- **Sentence:** GED also decreased the interleukin-13 and connective tissue growth factor expression by 1.89-folds (P < 0.05) and 2.2-folds (P < 0.005), respectively.
- **Claim:** GED decreased interleukin-13 and connective tissue growth factor expression by 1.89-folds and 2.2-folds, respectively, with P < 0.05 and P < 0.005.
- **False claim:** GED increased interleukin-13 and connective tissue growth factor expression by 1.89-folds and 2.2-folds, respectively, with P < 0.05 and P < 0.005.  (`decreased -> increased`)
- **Paraphrased claim (A):** GED reduced interleukin-13 expression by 1.89-fold and connective tissue growth factor expression by 2.2-fold, respectively, with P values less than 0.05 and less than 0.005.
- **Paraphrased false claim (B):** GED led to an increase in interleukin-13 and connective tissue growth factor expression by 1.89-fold and 2.2-fold, respectively, with P < 0.05 and P < 0.005.
- **C (not mentioned):** paraphrased claim with related
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 1.0, "sent_states_false": 0.0}

## 30. edit = direction

- **Sentence:** We also determined that ezetimibe significantly reduced the total cholesterol content in the intestinal mucosa.
- **Claim:** Ezetimibe significantly reduced the total cholesterol content in the intestinal mucosa of rats.
- **False claim:** Ezetimibe significantly increased the total cholesterol content in the intestinal mucosa of rats.  (`reduced -> increased`)
- **Paraphrased claim (A):** Ezetimibe markedly decreased the total cholesterol levels in the intestinal mucosa of rats.
- **Paraphrased false claim (B):** In rats, ezetimibe led to a significant rise in the total cholesterol levels within the intestinal mucosa.
- **C (not mentioned):** paraphrased claim with same_abstract_minus_source; removed sentence = the source sentence above
- checks: {"para_claim_fwd": 1.0, "para_claim_back": 1.0, "para_false_fwd": 1.0, "para_false_back": 1.0, "claim_states_false": 0.0, "sent_states_claim": 0.9959, "sent_states_false": 0.0}
