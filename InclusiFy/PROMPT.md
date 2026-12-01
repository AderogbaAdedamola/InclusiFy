You are a senior data scientist and full-stack Python engineer. Build a working hackathon prototype called "InclusiFy" for the UN SDG-themed(EXPANDING PRODUCTION: In the face of environmental responsibility) Finance Track. It must run locally with `streamlit run app.py` and be demo-ready.

CONTEXT
Hackathon problem: "How can fintech providers expand access to financial services and support business growth while encouraging responsible consumption, resource-efficient production, and environmentally sustainable investment?" Required: an ML model predicting who is likely to qualify for/access/use formal financial services, while identifying practices showing resource efficiency and sustainable potential, plus insights into key drivers. Judging: relevance 20%, innovation 20%, technical implementation 20% (prototype must really work), impact and scalability 20%, UX 10%, pitch 10%.
Primary user: a fintech product/expansion manager in an emerging market.
SDG mapping: 8.10, 9.3, 1.4, 5.a (inclusion); 12.6/12.2, 7, 13 (supporting, via country environmental layer). Be honest that the SDG 12 link is via proxies.

DATA
- Global Findex microdata (latest wave) at data/raw/findex.csv (or .dta). Use the codebook to map variable names. Countries: [NIGERIA, KENYA, GHANA, + one more]. Filter to these.
- Country-level indicators at data/raw/country_indicators.csv (IMF Financial Access Survey: bank branches and ATMs per 100k adults; emissions intensity; renewable energy share). If a file is missing, create a clearly labelled placeholder loader and tell me exactly which file and columns to supply. Never fabricate data silently.

STEP 1: DATA PREP (src/data_prep.py)
- Load, filter countries, standardise column names.
- Target: account (1 = has formal account, 0 = no).
- Features: age, female, education level, income quintile, employment status, urban/rural, mobile phone ownership, internet access, country.
- DO NOT use account_fin, account_mob, debit card ownership, or wage-into-account variables (target leakage).
- Handle missing values (documented imputation), encode categoricals, keep survey weights for descriptive stats.
- Save data/processed/model_table.parquet and print a data quality summary.

STEP 2: MODELING (src/train.py)
- Baseline: logistic regression. Main: LightGBM (fallback XGBoost or sklearn HistGradientBoosting).
- Stratified train/test split, plus leave-one-country-out evaluation.
- Report ROC-AUC, PR-AUC, precision, recall, F1 at a chosen threshold, and a calibration plot. Save metrics to outputs/metrics.json.
- Save a single sklearn Pipeline (preprocessing + model) with joblib to models/access_model.joblib.
- SHAP: compute global importance and save plots; provide a function that returns the top 3 reasons for one person.

STEP 3: OPPORTUNITY SEGMENT (src/segments.py)
- Score all people without an account. Define "ready but unbanked" as predicted probability >= threshold (default 0.6, configurable).
- Per country output: unbanked adults (survey-weighted), ready-but-unbanked share and count, and profile by gender, rural/urban, income quintile.
- Add a caveat in code and UI: this is a similarity score, not proof of adoption.

STEP 4: FAIRNESS AUDIT (src/fairness.py)
- Compare TPR, FPR, and calibration for female vs male and rural vs urban. Save a table and a chart. Add a short plain-language summary of any gaps.

STEP 5: COUNTRY PRIORITY SCORE (src/priority.py)
- Not an ML model. Min-max normalise: unbanked adults, ready-but-unbanked share, environmental pressure (emissions intensity, low renewable share), infrastructure gap (branches/ATMs per adult).
- Weighted sum with default weights stored in config.py. Provide a sensitivity analysis showing rank stability under different weights.

STEP 6: RESPONSIBLE-FINANCE PROXIES
- From Findex, build a simple "responsible-finance readiness" indicator (digital vs cash payments, formal saving, digital utility bill payment) if the fields exist. Label it clearly as a proxy, not verified environmental performance.

STEP 7: STREAMLIT APP (app.py + pages/)
Multipage app, clean modern UI, consistent colours, a sidebar country filter, and cached loading (st.cache_data / st.cache_resource). Use precomputed outputs so every page loads in under 3 seconds. Pages:
1. Overview: Plotly choropleth or bar map of account ownership, gap charts by gender, income, and rural/urban, headline KPI cards.
2. Drivers: SHAP chart with plain-language captions.
3. Opportunity Finder: pick a country, show the ready-but-unbanked segment size and profile, with a download-CSV button of segment aggregates (no personal identifiers).
4. Country Priority: ranked table and map, weights adjustable with sliders, live re-ranking.
5. Score a Person: form (age, gender, education, income quintile, employment, rural/urban, phone, internet, country) returning access probability, top 3 reasons, and a suggested product.
6. About and Limits: data sources, method, SDG mapping, honest limitations.

QUALITY RULES
- Project structure: data/raw, data/processed, models, outputs, src, pages, notebooks, config.py, requirements.txt, README.md.
- Modular, commented, reproducible (fixed random seeds). A `make_all.py` that runs steps 1 to 6 end to end.
- Never invent numbers. If data is missing, stop and tell me what is needed.
- Clearly state all limitations: survey data is cross-sectional, no default or repayment data, sustainability layer is proxy-based, results are associations not causal.
- Use anonymised survey data only.

DELIVERABLES
1. Working code for all steps.
2. requirements.txt.
3. README with problem, data, method, results table, SDG mapping, limitations, and run instructions.
4. A short results summary I can paste into slides (3 to 5 key findings with numbers from the real run).
5. A 4-minute demo script that walks through the app screens in order.

Work step by step. After each step, run it, show me the output, and fix errors before moving on. Ask me only if a file or variable name is genuinely ambiguous.