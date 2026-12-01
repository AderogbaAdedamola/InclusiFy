import streamlit as st
from src.ui import apply_style, page_header, sidebar_country_filter

st.set_page_config(page_title="InclusiFy | About and Limits", page_icon="◌", layout="wide")
apply_style(); sidebar_country_filter()
page_header("06 / Method & boundaries", "Useful, without overclaiming.", "InclusiFy connects financial inclusion signals to an exploratory market-planning lens. The evidence boundaries matter as much as the prototype.")
st.markdown("### Sources and geography")
st.markdown("- Global Findex anonymised microdata (user supplied; latest wave as available in the source file).\n- Country indicators supplied by the user: IMF Financial Access Survey branch and ATM density, and sourced emissions-intensity / renewable-energy share values. Record the source, unit, year, and transformations alongside the file.\n- Markets: Nigeria, Kenya, Ghana, and South Africa.")
st.markdown("### Method")
st.markdown("- Account ownership is the target; account-finance and account-mobile indicators, debit-card ownership, and wage-into-account variables are excluded from predictors.\n- Logistic regression baseline and LightGBM when installed; otherwise scikit-learn HistGradientBoosting. Stratified holdout and leave-one-country-out checks.\n- Survey weights support descriptive segment estimates; model fitting is unweighted. Missing predictors are imputed within the training pipeline (median for age, most frequent for categorical/binary fields).\n- Priority score is a min–max-normalised, adjustable weighted sum—not an ML model. Sensitivity scenarios show how rankings respond to weights.")
st.markdown("### SDG connection")
st.markdown("**Primary:** SDG 8.10, 9.3, 1.4, and 5.a via financial inclusion. **Supporting:** SDG 12.6 / 12.2, SDG 7, and SDG 13 only through country-level environmental proxies. This does not measure a fintech product's environmental impact, sustainable investment, or production practices.")
st.markdown("### Limitations")
st.markdown("- Survey data are cross-sectional; results are associations, not causal effects.\n- No default, repayment, transaction-level, business-growth, or product-adoption outcomes are supplied. Access similarity is not eligibility or proof of take-up.\n- Country-level environment and infrastructure indicators are proxies, with different units, years, and geographic granularity. Priority ranks depend on supplied values and chosen weights.\n- Fairness gaps are descriptive, threshold-sensitive, and not a fairness certification.\n- The responsible-finance readiness measure is a survey-behaviour proxy only; it is not verified environmental performance.\n- Model quality and segment sizes cannot be reported until actual anonymised data are provided and the pipeline is run.")
st.markdown("### Data and privacy")
st.markdown("Use only anonymised survey records. Do not input personal identifiers into the scenario form. The app does not intentionally save a scored profile.")
