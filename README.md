# InclusiFy

Decision tool for fintechs expanding financial inclusion in Africa: who is ready for formal finance, where to expand first, and where green financial products matter most. Built for the SDG 12 hackathon, Finance Track.

## Problem
Millions of adults lack formal financial services, and lenders rarely consider energy and climate need when deciding where to expand. Fintechs need to know who to reach, who the model fails, and which markets to prioritise.

## What it does
1. **Access model**: predicts whether an adult has a formal account (gradient boosting, AUC 0.82; logistic regression baseline 0.81).
2. **Opportunity Finder**: identifies unbanked adults whose profile closely resembles account holders ("ready but unbanked") by country.
3. **Country Priority**: adjustable weighted index combining unbanked share, ready share, infrastructure gap and a green-need proxy (emissions intensity, renewable electricity share, electricity access).
4. **Score a Person**: similarity score for a profile, with a with/without-internet comparison and a product hint.
5. **Fairness audit**: error rates for women vs men and rural vs urban.

## Data
- Global Findex 2024 microdata (World Bank): 8,001 adults in Nigeria, Kenya, Ghana, South Africa, Ethiopia, Tanzania, Uganda, Senegal.
- World Bank WDI (republishing IMF Financial Access Survey): bank branches and ATMs per 100k adults, CO2 emissions intensity, renewable electricity share, electricity access. Latest available year per country (2020 to 2024).

## Method
- Target: `account`. Features: gender, age, education, income quintile, rural/urban, workforce status, internet use, country.
- Excluded to avoid leakage: account_fin, account_mob, dig_account, wage and transfer receipt, digital payment variables.
- Evaluation: stratified 75/25 split and leave-one-country-out. Scores for segments and fairness are out-of-fold (5-fold).
- Drivers: permutation importance on the held-out set.
- Priority score: min-max normalised weighted sum, not ML.

## Results
- AUC 0.821 (test); leave-one-country-out AUC 0.72 to 0.89.
- Strongest driver: internet use, then age, education and country.
- Ready-but-unbanked share of all adults (score >= 0.6): Uganda 15.0%, Senegal 12.7%, Tanzania 12.5%, South Africa 12.4%, Ethiopia 9.8%, Nigeria 9.4%, Ghana 8.3%, Kenya 7.2%.
- Fairness: true positive rate is lower for women (0.90 vs 0.96 for men) and rural residents (0.90 vs 0.97 urban). The model under-recognises these groups, so we recommend per-group cut-offs and human review before any lender use.

## Limitations
- Cross-sectional survey: associations, not causes.
- No repayment or default data: scores mean similarity to account holders, not creditworthiness or likelihood to adopt.
- No phone-ownership variable in this file; internet use stands in for connectivity.
- Sustainability layer is country-level proxies, not measured business behaviour; indicator years differ.
- Only 8 countries, so min-max scaling exaggerates small differences in the priority ranking.

## SDG alignment
Primary: 8.10, 1.4, 5.a, 9.3 (financial inclusion). Supporting via proxies: 7, 12, 13.

## Run it