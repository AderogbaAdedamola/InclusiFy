from pathlib import Path
import plotly.express as px
import streamlit as st
from src.ui import apply_style, cached_metrics, cached_csv, page_header, require_ready, sidebar_country_filter

st.set_page_config(page_title="InclusiFy | Drivers", page_icon="◌", layout="wide")
apply_style(); sidebar_country_filter(); require_ready()
page_header("02 / Model signals", "What moves the score?", "Global model signals help explain where the fitted model finds separation. They are not causal levers.")
metrics = cached_metrics()
importance = cached_csv(str(Path("outputs") / "driver_importance.csv"))
if Path("outputs/shap_summary.png").exists():
    st.image("outputs/shap_summary.png", caption="Optional SHAP summary from the fitted model; interpretation is descriptive.")
else:
    fig = px.bar(importance.sort_values("importance"), x="importance", y="feature", orientation="h", color="importance", color_continuous_scale=["#bdd5bc", "#0d5946"], labels={"importance": "Permutation importance (ROC-AUC decrease)", "feature": ""})
    fig.update_layout(coloraxis_showscale=False, plot_bgcolor="#fffdf7", paper_bgcolor="#f4f0e5", font=dict(color="#173a32"), margin=dict(l=8,r=8,t=12,b=8))
    st.plotly_chart(fig, use_container_width=True)
st.caption("SHAP is optional. When unavailable or incompatible, permutation importance is shown. Neither method establishes causality or the effect of changing a feature.")
st.markdown("**Model in this run:** " + str(metrics["chosen_model"]))
st.json(metrics["holdout_metrics"])
