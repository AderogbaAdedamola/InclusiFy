# InclusiFy

**Inclusive-finance opportunity mapping with an explicit evidence boundary.** InclusiFy is a local Streamlit hackathon prototype for product and expansion teams exploring account access patterns in Nigeria, Kenya, Ghana, and South Africa. It connects a Findex access model to a transparent country-priority lens; it does not claim that inclusion causes environmental benefit.

## Setup status

This repository intentionally contains no fabricated/synthetic survey records, indicator values, model metrics, charts, or results. The app starts in a setup-needed state until the two real input files below are supplied. `RESULTS_SUMMARY.md` and `DEMO_SCRIPT.md` are intentionally not generated until a successful run on real, anonymised data.

## Run locally

From this project folder:

```powershell
python -m pip install -r requirements.txt
python make_all.py
streamlit run app.py
```

The pipeline stops at Step 1 with exact missing file names and required field guidance if inputs are absent. After a successful run, model artifacts and derived outputs are written to `models/` and `outputs/`. Keep source microdata local and anonymised.

## Required inputs

### `data/raw/findex.csv` or `data/raw/findex.dta`

A single latest-wave Global Findex file with at least one respondent-level record per row, codebook labels retained if possible, and these fields (aliases are normalized):

| Standard field | Common accepted names | Meaning / coding |
|---|---|---|
| `account` | `account`, `has_account`, `owns_account`, `formal_account`, `account_ownership` | Formal account target. Accepts 1=yes / 0=no, 1=yes / 2=no, or clear yes/no labels. **Do not substitute** `account_fin` or `account_mob`. |
| `age` | `age`, `age_years`, `respondent_age` | Age in years; nonnumeric values become missing and are imputed in the model pipeline. |
| `female` | `female`, `gender_female`, `sex_female`, `is_female` | Female=1 / male=0 (or 1/2 and common labels). |
| `education` | `education`, `educ`, `education_level`, `educational_attainment` | Categorical education level. |
| `income_quintile` | `income_quintile`, `inc_q`, `income_q`, `income_group`, `quintile` | Categorical income quintile. |
| `employment` | `employment`, `emp_in`, `employment_status`, `employed`, `work_status` | Employment status. |
| `urban_rural` | `urban_rural`, `urbanicity`, `residence`, `location_type`, `rural_urban`, `urban`, `rural` | Residence category; numeric source coding should follow the conventional urban=1/rural=2, or rural-indicator 1=rural / 0 or 2=urban convention. Review uncommon codebooks before use. |
| `mobile_phone` | `mobile_phone`, `mobile`, `phone`, `mobile_ownership`, `own_mobile_phone` | Phone ownership/access, yes=1 or 1/2. |
| `internet` | `internet`, `internet_access`, `used_internet`, `internet_use` | Internet access/use, yes=1 or 1/2. |
| `country` | `country`, `country_name`, `economy`, `economy_name`, `country_code`, `economy_code` | Country label or ISO3/numeric code. Countries retained: Nigeria, Kenya, Ghana, South Africa. |
| `survey_weight` | `survey_weight`, `weight`, `wgt`, `wgt_pop`, `weight_pop`, `individual_weight` | Positive respondent survey weight used for descriptive estimates. No equal-weight fallback is silently applied. |

The model only receives the specified demographic/access predictors. `account_fin`, `account_mob`, debit-card ownership, and wage-into-account fields are explicitly excluded to avoid target leakage. Optional responsible-finance proxy fields recognized when present: digital payments (`digital_payments`, `digital_payment`, `made_digital_payment`, `pay_digital`, `any_dig_payment`), formal saving (`formal_saving`, `saved_formally`, `saved_at_financial_institution`, `saved_financial_institution`, `save_fins`), and digital utility-bill payment (`digital_utility_payment`, `paid_utility_bills_digitally`, `utility_bills_digital`, `utility_payment_digital`, `paid_utility_bill_dig`). Confirm mapping and coding against the release codebook.

### `data/raw/country_indicators.csv`

Exact required columns (one row for each of the four countries):

```csv
country,bank_branches_per_100k,atms_per_100k,emissions_intensity,renewable_energy_share
```

Use sourced values and record source, reference year, units, and any transformations outside this minimal schema (for example alongside your source file). `emissions_intensity` must be consistently defined across countries; renewable share must use one consistent scale. The pipeline does not impute these country-level values.

The loader reports the exact missing file or columns. It accepts both Findex `.csv` and `.dta` files; Stata reading requires `pyreadstat` from `requirements.txt`.

## What the pipeline does

1. **Prepare:** normalize names and country labels; retain the four markets; reject rows without binary account target or positive survey weight; save `data/processed/model_table.parquet` and print quality counts. Missing predictors are imputed only inside fitted pipelines (median for age, most frequent for categorical/binary fields).
2. **Train:** compare a logistic-regression baseline with LightGBM when installed (otherwise scikit-learn HistGradientBoosting); stratified holdout evaluation; leave-one-country-out evaluation; ROC-AUC, PR-AUC, precision, recall and F1 at threshold 0.60; calibration plot; save a single fitted sklearn Pipeline to `models/access_model.joblib` and metrics to `outputs/metrics.json`. SHAP is optional; permutation importance is the graceful fallback.
3. **Opportunity segment:** score unbanked respondents; report survey-weighted unbanked totals and ready-but-unbanked score-share/weighted counts, plus gender, residence, and income profiles. This similarity score is **not proof of adoption**.
4. **Fairness:** compare TPR, FPR, and Brier calibration by female/male and rural/urban groups; produce a table, chart, and plain-language gap note.
5. **Country priority:** min–max-normalized weighted sum of unbanked adults, ready-share, environmental pressure, and infrastructure gaps; includes weight sensitivity. This is a decision aid, **not an ML model**.
6. **Responsible-finance proxy:** if all three relevant survey fields exist, summarize digital payment, formal saving, and digital utility payment as a survey-behaviour proxy; otherwise record which optional fields are missing and do not invent a measure.

Outputs are reproducible with random seed 42. The app uses Streamlit cached data and model loading; aggregate downloads contain no personal identifiers.

## Results and limitations

There are no results until you run the pipeline on supplied data. Read generated metrics, plots, and segment outputs before making claims. `RESULTS_SUMMARY.md` and `DEMO_SCRIPT.md` are to be written only after a real successful run.

- Global Findex is cross-sectional; associations are not causal.
- There are no default, repayment, transactional, business-growth, or product-adoption outcomes. Scores are not credit qualification, future adoption, or proof of demand.
- Survey-weighted descriptive totals do not make the model training itself weighted; estimates depend on the precise supplied survey-weight definition.
- Country environmental and infrastructure data are proxies and may differ in year, unit, and geographic granularity. SDG 12.6/12.2, SDG 7, and SDG 13 links are proxy-based only—not measured environmental impact or responsible production.
- Fairness gaps are descriptive, threshold-dependent, and do not establish fairness certification.
- Results depend on input quality, codebook mappings, country coverage, model choice, and priority weights; validate before any deployment or policy decision.

## Project map

```text
config.py                 shared paths, country list, aliases and default weights
make_all.py               six-step reproducible pipeline
app.py                    Streamlit overview and setup-needed entry point
pages/                    six multipage views
src/data_prep.py          input validation, mapping and model-table creation
src/train.py              modeling, evaluation, importance and local explanation
src/segments.py           weighted opportunity profiles
src/fairness.py           group metrics and gap summary
src/priority.py           weighted ranking and sensitivity analysis
src/responsible_proxy.py  optional survey-behaviour proxy
data/raw/                user-supplied inputs (not bundled)
data/processed/           derived parquet table
models/                   fitted pipeline
outputs/                  metrics and aggregate outputs
notebooks/                reserved for exploratory analysis
```
