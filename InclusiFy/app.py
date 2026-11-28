import pandas as pd
import plotly.express as px
import streamlit as st
from src.ui import apply_style, cached_processed, page_header, require_ready, sidebar_country_filter

st.set_page_config(page_title="InclusiFy | Overview", page_icon="◌", layout="wide")
apply_style()
selected = sidebar_country_filter()
require_ready()
data = cached_processed()
if selected != "All four countries":
    data = data[data.country.eq(selected)].copy()
page_header("01 / Landscape", "Access, seen clearly.", "A survey-weighted view of formal account ownership across four markets. Every visual below is calculated from supplied anonymised data.")
weights = data["survey_weight"]
weighted_access = (data["account"].astype(float) * weights).sum() / weights.sum()
unbanked_weight = weights[data["account"].eq(0)].sum()
c1, c2, c3 = st.columns(3)
c1.metric("Weighted account ownership", f"{weighted_access:.1%}")
c2.metric("Weighted unbanked adults", f"{unbanked_weight:,.0f}")
c3.metric("Respondents in view", f"{len(data):,}")
st.markdown('<div class="section-label">Where the access gap appears</div>', unsafe_allow_html=True)
rates = data.assign(weighted_account=data.account.astype(float) * data.survey_weight).groupby("country", observed=True).agg(weighted_account=("weighted_account", "sum"), weight=("survey_weight", "sum")).reset_index()
rates["account_rate"] = rates["weighted_account"] / rates["weight"]
fig = px.bar(rates, x="country", y="account_rate", color="account_rate", color_continuous_scale=["#bdd5bc", "#0d5946"], labels={"account_rate": "Weighted account ownership", "country": ""})
fig.update_layout(coloraxis_showscale=False, yaxis_tickformat=".0%", plot_bgcolor="#fffdf7", paper_bgcolor="#f4f0e5", margin=dict(l=8,r=8,t=12,b=8), font=dict(color="#173a32"))
st.plotly_chart(fig, use_container_width=True)
st.markdown('<div class="section-label">The same question, across three lenses</div>', unsafe_allow_html=True)
group_columns = st.columns(3)
for column, field, title in zip(group_columns, ["female", "urban_rural", "income_quintile"], ["Gender", "Residence", "Income quintile"]):
    grouped = data.assign(weighted_account=data.account.astype(float) * data.survey_weight).groupby(field, dropna=False, observed=True).agg(weighted_account=("weighted_account", "sum"), weight=("survey_weight", "sum")).reset_index()
    grouped["account_rate"] = grouped["weighted_account"] / grouped["weight"]
    grouped[field] = grouped[field].fillna("Missing").astype(str)
    if field == "female":
        grouped[field] = grouped[field].replace({"1.0": "Female", "0.0": "Male", "1": "Female", "0": "Male"})
    with column:
        st.markdown(f"**{title}**")
        chart = px.bar(grouped, x=field, y="account_rate", color=field, color_discrete_sequence=["#0d5946", "#d28e45", "#7d8c84", "#bdd5bc"], labels={"account_rate": "Weighted access", field: ""})
        chart.update_layout(showlegend=False, yaxis_tickformat=".0%", plot_bgcolor="#fffdf7", paper_bgcolor="#f4f0e5", margin=dict(l=4,r=4,t=8,b=8), font=dict(color="#173a32"))
        st.plotly_chart(chart, use_container_width=True)

st.markdown('<div class="note">Survey-weighted descriptions only. These patterns are associations in cross-sectional data, not causal effects or proof that any person will adopt a product.</div>', unsafe_allow_html=True)
