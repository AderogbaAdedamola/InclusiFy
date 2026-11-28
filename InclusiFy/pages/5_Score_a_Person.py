import pandas as pd
import streamlit as st
from src.train import FEATURES, top_reasons
from src.ui import apply_style, cached_model, cached_processed, page_header, require_ready, sidebar_country_filter

st.set_page_config(page_title="InclusiFy | Score a Person", page_icon="◌", layout="wide")
apply_style(); sidebar_country_filter(); require_ready()
page_header("05 / Scenario", "Test a profile, not a person.", "Explore how a synthetic form input maps to the survey-trained model. Do not enter identifying or sensitive real-client data.")
data = cached_processed()
model = cached_model()
with st.form("profile_form"):
    c1, c2, c3 = st.columns(3)
    age = c1.number_input("Age", min_value=18, max_value=100, value=30)
    gender = c1.selectbox("Gender", ["Female", "Male"])
    education_values = sorted(data.education.dropna().astype(str).unique())
    income_values = sorted(data.income_quintile.dropna().astype(str).unique())
    employment_values = sorted(data.employment.dropna().astype(str).unique())
    education_missing = not education_values
    income_missing = not income_values
    employment_missing = not employment_values
    education_values = education_values or ["(no observed categories)"]
    income_values = income_values or ["(no observed categories)"]
    employment_values = employment_values or ["(no observed categories)"]
    education = c2.selectbox("Education", education_values)
    income = c2.selectbox("Income quintile", income_values)
    employment = c2.selectbox("Employment", employment_values)
    location = c3.selectbox("Residence", ["Urban", "Rural"])
    phone = c3.selectbox("Mobile phone", ["Yes", "No"])
    internet = c3.selectbox("Internet access", ["Yes", "No"])
    country = c3.selectbox("Country", ["NIGERIA", "KENYA", "GHANA", "SOUTH AFRICA"])
    submitted = st.form_submit_button("Estimate access pattern")
if submitted:
    person = {"age": age, "female": 1 if gender == "Female" else 0,
              "education": pd.NA if education_missing else education,
              "income_quintile": pd.NA if income_missing else income,
              "employment": pd.NA if employment_missing else employment,
              "urban_rural": location, "mobile_phone": 1 if phone == "Yes" else 0,
              "internet": 1 if internet == "Yes" else 0, "country": country}
    probability = float(model.predict_proba(pd.DataFrame([person])[FEATURES])[0, 1])
    st.metric("Modelled account-access similarity", f"{probability:.1%}")
    st.caption("Not a probability of qualification, adoption, or future behaviour. Use only for product-design exploration.")
    st.markdown("#### Local model sensitivities")
    reasons = top_reasons(model, person, data)
    st.dataframe(pd.DataFrame(reasons), use_container_width=True, hide_index=True)
    if phone == "No" or internet == "No":
        product = "Consider assisted onboarding or a low-bandwidth / USSD-compatible account pathway."
    elif location == "Rural":
        product = "Consider testing agent-assisted access alongside a low-fee basic account."
    else:
        product = "Consider testing a transparent, low-fee transactional account with clear opt-in digital access."
    st.markdown("**Illustrative product hypothesis:** " + product)
    st.caption("The product prompt is a design hypothesis, not a personalised recommendation or validated intervention.")
