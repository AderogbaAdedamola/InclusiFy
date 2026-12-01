import streamlit as st
import plotly.express as px
from InclusiFy.old_scalfold.config import PRIORITY_WEIGHTS
from src.priority import score_countries
from src.ui import apply_style, cached_csv, cached_indicators, page_header, require_ready, sidebar_country_filter

st.set_page_config(page_title="InclusiFy | Country Priority", page_icon="◌", layout="wide")
apply_style(); sidebar_country_filter(); require_ready()
page_header("04 / Expansion lens", "Prioritise with your values.", "A transparent weighted index combines observed access need, model segment share, environmental-pressure proxies, and infrastructure gaps. It is not an ML prediction.")
segments = cached_csv("outputs/opportunity_segments.csv")
weights = {
    "unbanked_adults": st.slider("Unbanked adults", 0.0, 1.0, PRIORITY_WEIGHTS["unbanked_adults"], 0.05),
    "ready_share": st.slider("Ready-but-unbanked share", 0.0, 1.0, PRIORITY_WEIGHTS["ready_share"], 0.05),
    "environmental_pressure": st.slider("Environmental pressure", 0.0, 1.0, PRIORITY_WEIGHTS["environmental_pressure"], 0.05),
    "infrastructure_gap": st.slider("Infrastructure gap", 0.0, 1.0, PRIORITY_WEIGHTS["infrastructure_gap"], 0.05),
}
if sum(weights.values()) == 0:
    st.warning("Increase at least one weight to rank markets.")
else:
    ranked, _ = score_countries(segments, cached_indicators(), weights)
    st.dataframe(ranked[["rank", "country", "priority_score", "unbanked_adults_weighted", "ready_but_unbanked_share", "environmental_pressure_norm", "infrastructure_gap_norm"]], use_container_width=True, hide_index=True)
    ranked["iso3"] = ranked["country"].map({"NIGERIA": "NGA", "KENYA": "KEN", "GHANA": "GHA", "SOUTH AFRICA": "ZAF"})
    map_fig = px.choropleth(ranked, locations="iso3", locationmode="ISO-3", color="priority_score", hover_name="country", scope="africa", color_continuous_scale=["#bdd5bc", "#0d5946"], labels={"priority_score": "Priority score"})
    map_fig.update_layout(paper_bgcolor="#f4f0e5", margin=dict(l=0, r=0, t=10, b=0), font=dict(color="#173a32"))
    st.plotly_chart(map_fig, use_container_width=True)
    st.download_button("Download current ranking", ranked.to_csv(index=False).encode("utf-8"), "country_priority_current.csv", "text/csv")
    sensitivity = cached_csv("outputs/priority_sensitivity.csv")
    st.markdown("#### Default-weight sensitivity")
    st.dataframe(sensitivity.pivot(index="country", columns="scenario", values="rank"), use_container_width=True)
st.caption("Indicators are min–max normalised within the four supplied countries; tied values have no relative discrimination. Results change with weights and data vintage. Environmental columns are proxies, not lifecycle assessments.")
